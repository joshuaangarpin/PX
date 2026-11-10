"""PRUEBA 2b (v2: cada hilo lee 4 bytes seguidos, sin choques en memoria compartida): el mismo bloque MLP de Qwen2.5-1.5B, ahora con pesos comprimidos a 4 bits (como Ollama).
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
# v2b: 8 copias distintas de los pesos (8 bloques, ~186 MB) para que la cache L2 de la tarjeta (24 MB) no los guarde:
# en un modelo real cada uno de los 28 bloques tiene pesos distintos y hay que leerlos de la memoria grande.
NB = 8
COPIAS = [(Qg, Sg, Qu, Su, Qd, Sd)] + [tuple(a.copy() for a in (Qg, Sg, Qu, Su, Qd, Sd)) for _ in range(NB - 1)]
turno = [0]
bytes4 = sum(a.nbytes for a in (Qg, Sg, Qu, Su, Qd, Sd))

def referencia(x):   # misma cuenta con los pesos descomprimidos, en el procesador de la tarjeta sin fusionar
    xf = x.astype(cp.float32)
    xn = ((xf * (1.0 / cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * gam).astype(cp.float32)
    g = (Dg @ xn).astype(cp.float16).astype(cp.float32); u = (Du @ xn).astype(cp.float16).astype(cp.float32)
    h = (g / (1 + cp.exp(-g)) * u).astype(cp.float16).astype(cp.float32)
    return (Dd @ h).astype(cp.float16).astype(cp.float32) + xf

SRC = r'''
#include <cuda_fp16.h>
// v2: cada hilo lee 4 bytes seguidos (8 pesos) -> la tarjeta lee la memoria en bloque, sin choques en la memoria compartida
__device__ __forceinline__ float punto8(unsigned w, float esc, float4 a, float4 b){
  float r = (float)((int)( w        & 15u) - 8) * a.x + (float)((int)((w >> 4)  & 15u) - 8) * a.y
          + (float)((int)((w >> 8)  & 15u) - 8) * a.z + (float)((int)((w >> 12) & 15u) - 8) * a.w
          + (float)((int)((w >> 16) & 15u) - 8) * b.x + (float)((int)((w >> 20) & 15u) - 8) * b.y
          + (float)((int)((w >> 24) & 15u) - 8) * b.z + (float)((int)( w >> 28       ) - 8) * b.w;
  return r * esc;
}
extern "C" __global__ void k1q(const __half* __restrict__ x, const __half* __restrict__ gam,
    const unsigned* __restrict__ Qg, const __half* __restrict__ Sg, const unsigned* __restrict__ Qu, const __half* __restrict__ Su,
    __half* __restrict__ h, int H, int I, float eps){
  extern __shared__ float4 xn4[]; float* xn = (float*)xn4; __shared__ float red[32];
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
  int nw = H / 8; float ag = 0.f, au = 0.f;
  const unsigned* qg = Qg + (size_t)fila*nw; const unsigned* qu = Qu + (size_t)fila*nw;
  const __half* sg = Sg + (size_t)fila*(H/32); const __half* su = Su + (size_t)fila*(H/32);
  for (int w = lane; w < nw; w += 32){
    float4 a = xn4[2*w], b = xn4[2*w+1];
    ag += punto8(qg[w], __half2float(sg[w >> 2]), a, b);
    au += punto8(qu[w], __half2float(su[w >> 2]), a, b); }
  for (int o = 16; o > 0; o >>= 1){ ag += __shfl_down_sync(0xffffffff, ag, o); au += __shfl_down_sync(0xffffffff, au, o); }
  if (lane == 0){ float g2 = __half2float(__float2half(ag)), u2 = __half2float(__float2half(au)); h[fila] = __float2half(g2 / (1.f + __expf(-g2)) * u2); }
}
extern "C" __global__ void k2q(const unsigned* __restrict__ Qd, const __half* __restrict__ Sd, const __half* __restrict__ h,
                               const __half* __restrict__ x, float* __restrict__ y, int H, int I){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (fila >= H) return;
  int nw = I / 8; float a = 0.f;
  const unsigned* q = Qd + (size_t)fila*nw; const __half* sd = Sd + (size_t)fila*(I/32);
  const uint4* h8 = (const uint4*)h;                 // 8 valores de h de una vez (16 bytes), desde la cache de la tarjeta
  for (int w = lane; w < nw; w += 32){
    uint4 v = h8[w]; const __half2* p = (const __half2*)&v;
    float2 f0 = __half22float2(p[0]), f1 = __half22float2(p[1]), f2 = __half22float2(p[2]), f3 = __half22float2(p[3]);
    a += punto8(q[w], __half2float(sd[w >> 2]), make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y)); }
  for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
  if (lane == 0) y[fila] = __half2float(__float2half(a)) + __half2float(x[fila]);
}'''
mod = cp.RawModule(code=SRC, options=('-std=c++14',))
k1q, k2q = mod.get_function('k1q'), mod.get_function('k2q')
hbuf = cp.empty(I, cp.float16); ybuf = cp.empty(H, cp.float32)
def px4(x):
    Qg, Sg, Qu, Su, Qd, Sd = COPIAS[turno[0] % NB]; turno[0] += 1
    k1q(((I*32 + 255)//256,), (256,), (x, gam, Qg, Sg, Qu, Su, hbuf, np.int32(H), np.int32(I), np.float32(EPS)), shared_mem=H*4)
    k2q(((H*32 + 255)//256,), (256,), (Qd, Sd, hbuf, x, ybuf, np.int32(H), np.int32(I)))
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
print(f'B4 v2b) forma PX con 4 bits, 8 bloques distintos (sin ayuda de la cache): {t4:.3f} ms por bloque | {bytes4/t4/1e6:.0f} GB/s efectivos')
print(f'Diferencia con la referencia descomprimida: {dif:.2e} | error que mete la compresion en los pesos: {err_comp:.1%}')
print(f'28 bloques MLP: {28*t4:.2f} ms por palabra')
print(f'Ollama (prueba 1): 986 MB por palabra en 7.6 ms = {986/7.6:.0f} GB/s efectivos con el modelo completo')
