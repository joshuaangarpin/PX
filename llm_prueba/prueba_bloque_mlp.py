"""PRUEBA: idea de la PX (todo dentro de la tarjeta, en pocas pasadas) aplicada a UNA pieza de una IA de lenguaje.
Pieza: el bloque MLP de Qwen2.5-1.5B al generar una palabra (oculta 1536, intermedia 8960, pesos en fp16).
  A) Forma comun: CuPy/cuBLAS, una operacion por paso (norma, 2 multiplicaciones, SiLU, multiplicacion, suma).
  B) Forma PX: 2 nucleos fusionados escritos a mano (norma + 2 multiplicaciones + SiLU en uno; multiplicacion + suma en otro).
Mide tiempo por bloque, ancho de banda logrado y si los dos dan el mismo resultado. Pesos al azar (la velocidad no depende de los valores)."""
import time, numpy as np, cupy as cp
H, I, REP = 1536, 8960, 300
rs = cp.random.RandomState(1)
Wg = (rs.standard_normal((I, H), dtype=cp.float32) * 0.02).astype(cp.float16)
Wu = (rs.standard_normal((I, H), dtype=cp.float32) * 0.02).astype(cp.float16)
Wd = (rs.standard_normal((H, I), dtype=cp.float32) * 0.02).astype(cp.float16)
gam = (1 + 0.1 * rs.standard_normal(H, dtype=cp.float32)).astype(cp.float16)
x = rs.standard_normal(H, dtype=cp.float32).astype(cp.float16)
EPS = 1e-6

def comun(x):
    xf = x.astype(cp.float32)
    xn = (xf * cp.reciprocal(cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * gam
    g = Wg @ xn; u = Wu @ xn
    gf = g.astype(cp.float32)
    h = (gf / (1 + cp.exp(-gf)) * u.astype(cp.float32)).astype(cp.float16)
    return (Wd @ h).astype(cp.float32) + xf

SRC = r'''
#include <cuda_fp16.h>
extern "C" __global__ void k1(const __half* __restrict__ x, const __half* __restrict__ gam, const __half2* __restrict__ Wg,
                              const __half2* __restrict__ Wu, __half* __restrict__ h, int H, int I, float eps){
  extern __shared__ float xn[];                       // la norma se calcula dentro de cada bloque: nada vuelve al procesador
  __shared__ float red[32];
  float s = 0.f;
  for (int k = threadIdx.x; k < H; k += blockDim.x){ float v = __half2float(x[k]); s += v*v; }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32){ float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o); if (threadIdx.x == 0) red[0] = rsqrtf(t / H + eps); }
  __syncthreads();
  float r = red[0];
  for (int k = threadIdx.x; k < H; k += blockDim.x)  // igual que la forma comun: redondeo a fp16 antes y despues de gamma
    xn[k] = __half2float(__float2half(__half2float(__float2half(__half2float(x[k]) * r)) * __half2float(gam[k])));
  __syncthreads();
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= I) return;
  const __half2* wg = Wg + (size_t)warp * (H/2); const __half2* wu = Wu + (size_t)warp * (H/2);
  float ag = 0.f, au = 0.f;
  for (int k = lane; k < H/2; k += 32){ float2 a = __half22float2(wg[k]), b = __half22float2(wu[k]);
    float x0 = xn[2*k], x1 = xn[2*k+1]; ag += a.x*x0 + a.y*x1; au += b.x*x0 + b.y*x1; }
  for (int o = 16; o > 0; o >>= 1){ ag += __shfl_down_sync(0xffffffff, ag, o); au += __shfl_down_sync(0xffffffff, au, o); }
  if (lane == 0){ float g = __half2float(__float2half(ag)), u = __half2float(__float2half(au)); h[warp] = __float2half(g / (1.f + __expf(-g)) * u); }
}
extern "C" __global__ void k2(const __half2* __restrict__ Wd, const __half2* __restrict__ h2, const __half* __restrict__ x,
                              float* __restrict__ y, int H, int I){
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= H) return;
  const __half2* w = Wd + (size_t)warp * (I/2); float a = 0.f;
  for (int k = lane; k < I/2; k += 32){ float2 p = __half22float2(w[k]), q = __half22float2(h2[k]); a += p.x*q.x + p.y*q.y; }
  for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
  if (lane == 0) y[warp] = __half2float(__float2half(a)) + __half2float(x[warp]);
}'''
mod = cp.RawModule(code=SRC, options=('-std=c++14',))
k1, k2 = mod.get_function('k1'), mod.get_function('k2')
hbuf = cp.empty(I, cp.float16); ybuf = cp.empty(H, cp.float32)
def px(x):
    k1(((I*32 + 255)//256,), (256,), (x, gam, Wg, Wu, hbuf, np.int32(H), np.int32(I), np.float32(EPS)), shared_mem=H*4)
    k2(((H*32 + 255)//256,), (256,), (Wd, hbuf, x, ybuf, np.int32(H), np.int32(I)))
    return ybuf

def medir(f):
    for _ in range(20): f(x)
    cp.cuda.Stream.null.synchronize()
    e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
    for _ in range(REP): f(x)
    e1.record(); e1.synchronize()
    return cp.cuda.get_elapsed_time(e0, e1) / REP   # ms por bloque

dev = cp.cuda.runtime.getDeviceProperties(0)
print('Tarjeta:', dev['name'].decode())
bytes_pesos = (Wg.nbytes + Wu.nbytes + Wd.nbytes)
ya, yb = comun(x), px(x).copy()
dif = float(cp.max(cp.abs(ya - yb)) / (cp.max(cp.abs(ya)) + 1e-12))
ta, tb = medir(comun), medir(px)
print(f'Pesos leidos por bloque: {bytes_pesos/1e6:.1f} MB')
print(f'A) forma comun (CuPy/cuBLAS, ~9 pasadas): {ta:.3f} ms por bloque | {bytes_pesos/ta/1e6:.0f} GB/s')
print(f'B) forma PX (2 nucleos fusionados):       {tb:.3f} ms por bloque | {bytes_pesos/tb/1e6:.0f} GB/s')
print(f'B es {ta/tb:.2f} veces la velocidad de A' + (' (mas rapida)' if tb < ta else ' (mas lenta)'))
print(f'Diferencia de resultado entre A y B: {dif:.2e} (relativa al mayor valor; con fp16, menos de 1e-2 es normal)')
print(f'Un modelo de 28 bloques: A {28*ta:.1f} ms/palabra solo en MLP, B {28*tb:.1f} ms/palabra')
