"""PRUEBA 2: el mismo bloque MLP de Qwen2.5-1.5B, ahora con pesos comprimidos a 4 bits (como Ollama).
Formato: grupos de 32 pesos, cada grupo con 1 escala en fp16 y 32 enteros de 4 bits (tipo Q4_0 de llama.cpp, 4,5 bits por peso).
  B4) Forma PX con 4 bits: 2 nucleos fusionados que leen los 4 bits y los descomprimen dentro de la tarjeta, sin escribir la matriz grande.
  B16) Forma PX con 16 bits (la de la prueba 1), para comparar.
Comparacion justa con Ollama: GB/s efectivos (bytes de pesos leidos por segundo). Ollama: archivo de 986 MB leido una vez por palabra."""
import numpy as np, cupy as cp
H, I, REP, G = 1536, 8960, 300, 32
rs = cp.random.RandomState(1)
def pesos(r, c): return rs.standard_normal((r, c), dtype=cp.float32) * 0.02
Wg, Wu, Wd = pesos(I, H), pesos(I, H), pesos(H, I)
gam = (1 + 0.1 * rs.standard_normal(H, dtype=cp.float32)).astype(cp.float16)
x = rs.standard_normal(H, dtype=cp.float32).astype(cp.float16)
EPS = 1e-6

def comprimir(W):
    r, c = W.shape; Wg_ = W.reshape(r, c // G, G)
    s = cp.maximum(cp.abs(Wg_).max(axis=2) / 7.0, 1e-12).astype(cp.float16)
    q = cp.clip(cp.rint(Wg_ / s.astype(cp.float32)[..., None]) + 8, 0, 15).astype(cp.uint8).reshape(r, c)
    paq = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(cp.uint8)           # byte j = peso 2j (bajo) + peso 2j+1 (alto)
    deq = ((q.astype(cp.float32) - 8).reshape(r, c // G, G) * s.astype(cp.float32)[..., None]).reshape(r, c)
    return cp.ascontiguousarray(paq), cp.ascontiguousarray(s), deq
Qg, Sg, Dg = comprimir(Wg); Qu, Su, Du = comprimir(Wu); Qd, Sd, Dd = comprimir(Wd)
bytes4 = sum(a.nbytes for a in (Qg, Sg, Qu, Su, Qd, Sd))

def referencia(x):   # misma cuenta con los pesos descomprimidos, en el procesador de la tarjeta sin fusionar
    xf = x.astype(cp.float32)
    xn = ((xf * (1.0 / cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * gam).astype(cp.float32)
    g = (Dg @ xn).astype(cp.float16).astype(cp.float32); u = (Du @ xn).astype(cp.float16).astype(cp.float32)
    h = (g / (1 + cp.exp(-g)) * u).astype(cp.float16).astype(cp.float32)
    return (Dd @ h).astype(cp.float16).astype(cp.float32) + xf

SRC = r'''
#include <cuda_fp16.h>
__device__ __forceinline__ float punto32(const uint4 v, float esc, const float* xs){
  const unsigned w[4] = {v.x, v.y, v.z, v.w}; float a = 0.f;
  #pragma unroll
  for (int k = 0; k < 4; k++){
    #pragma unroll
    for (int b = 0; b < 4; b++){ unsigned by = (w[k] >> (8*b)) & 255u; int j = 2*(4*k + b);
      a += (float)((int)(by & 15u) - 8) * xs[j] + (float)((int)(by >> 4) - 8) * xs[j+1]; } }
  return a * esc;
}
extern "C" __global__ void k1q(const __half* __restrict__ x, const __half* __restrict__ gam,
    const uint4* __restrict__ Qg, const __half* __restrict__ Sg, const uint4* __restrict__ Qu, const __half* __restrict__ Su,
    __half* __restrict__ h, int H, int I, float eps){
  extern __shared__ float xn[]; __shared__ float red[32];
  float s = 0.f;
  for (int k = threadIdx.x; k < H; k += blockDim.x){ float v = __half2float(x[k]); s += v*v; }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32){ float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o); if (threadIdx.x == 0) red[0] = rsqrtf(t / H + eps); }
  __syncthreads();
  float r = red[0];
  for (int k = threadIdx.x; k < H; k += blockDim.x)
    xn[k] = __half2float(__float2half(__half2float(__float2half(__half2float(x[k]) * r)) * __half2float(gam[k])));
  __syncthreads();
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (fila >= I) return;
  int ng = H / 32; float ag = 0.f, au = 0.f;
  for (int g = lane; g < ng; g += 32){
    ag += punto32(Qg[(size_t)fila*ng + g], __half2float(Sg[(size_t)fila*ng + g]), xn + 32*g);
    au += punto32(Qu[(size_t)fila*ng + g], __half2float(Su[(size_t)fila*ng + g]), xn + 32*g); }
  for (int o = 16; o > 0; o >>= 1){ ag += __shfl_down_sync(0xffffffff, ag, o); au += __shfl_down_sync(0xffffffff, au, o); }
  if (lane == 0){ float g2 = __half2float(__float2half(ag)), u2 = __half2float(__float2half(au)); h[fila] = __float2half(g2 / (1.f + __expf(-g2)) * u2); }
}
extern "C" __global__ void k2q(const uint4* __restrict__ Qd, const __half* __restrict__ Sd, const __half* __restrict__ h,
                               const __half* __restrict__ x, float* __restrict__ y, int H, int I){
  extern __shared__ float hs[];
  for (int k = threadIdx.x; k < I; k += blockDim.x) hs[k] = __half2float(h[k]);
  __syncthreads();
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (fila >= H) return;
  int ng = I / 32; float a = 0.f;
  for (int g = lane; g < ng; g += 32) a += punto32(Qd[(size_t)fila*ng + g], __half2float(Sd[(size_t)fila*ng + g]), hs + 32*g);
  for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
  if (lane == 0) y[fila] = __half2float(__float2half(a)) + __half2float(x[fila]);
}'''
mod = cp.RawModule(code=SRC, options=('-std=c++14',))
k1q, k2q = mod.get_function('k1q'), mod.get_function('k2q')
hbuf = cp.empty(I, cp.float16); ybuf = cp.empty(H, cp.float32)
def px4(x):
    k1q(((I*32 + 255)//256,), (256,), (x, gam, Qg, Sg, Qu, Su, hbuf, np.int32(H), np.int32(I), np.float32(EPS)), shared_mem=H*4)
    k2q(((H*32 + 255)//256,), (256,), (Qd, Sd, hbuf, x, ybuf, np.int32(H), np.int32(I)), shared_mem=I*4)
    return ybuf
def medir(f):
    for _ in range(20): f(x)
    cp.cuda.Stream.null.synchronize(); e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
    for _ in range(REP): f(x)
    e1.record(); e1.synchronize(); return cp.cuda.get_elapsed_time(e0, e1) / REP
print('Tarjeta:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
ya, yb = referencia(x), px4(x).copy()
dif = float(cp.max(cp.abs(ya - yb)) / (cp.max(cp.abs(ya)) + 1e-12))
t4 = medir(px4)
err_comp = float(cp.linalg.norm(Dg - Wg) / cp.linalg.norm(Wg))
print(f'Pesos comprimidos por bloque: {bytes4/1e6:.1f} MB (en 16 bits eran 82.6 MB)')
print(f'B4) forma PX con 4 bits: {t4:.3f} ms por bloque | {bytes4/t4/1e6:.0f} GB/s efectivos')
print(f'Diferencia con la referencia descomprimida: {dif:.2e} | error que mete la compresion en los pesos: {err_comp:.1%}')
print(f'28 bloques MLP: {28*t4:.2f} ms por palabra')
print(f'Ollama (prueba 1): 986 MB por palabra en 7.6 ms = {986/7.6:.0f} GB/s efectivos con el modelo completo')
