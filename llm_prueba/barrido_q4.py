"""BARRIDO: 36 variantes del nucleo PX de 4 bits para el bloque MLP de Qwen2.5-1.5B, medidas de forma honesta
(8 bloques con pesos distintos que se turnan, ~186 MB, para que la cache L2 de 24 MB no haga trampa).
Cambia: hilos por fila (8/16/32), bytes que lee cada hilo de una vez (4/8/16), hilos por grupo (128/256), desenrollar (1/2).
Cada variante se comprueba contra la cuenta normal; si da distinto, se marca y no cuenta. Guarda barrido_q4.csv."""
import itertools, time, numpy as np, cupy as cp
H, I, G, REP, NB, EPS = 1536, 8960, 32, 200, 8, 1e-6
rs = cp.random.RandomState(1)
gam = (1 + 0.1 * rs.standard_normal(H, dtype=cp.float32)).astype(cp.float16)
x = rs.standard_normal(H, dtype=cp.float32).astype(cp.float16)
def comprimir(W):
    r, c = W.shape; Wg_ = W.reshape(r, c // G, G)
    s = cp.maximum(cp.abs(Wg_).max(axis=2) / 7.0, 1e-12).astype(cp.float16)
    q = cp.clip(cp.rint(Wg_ / s.astype(cp.float32)[..., None]) + 8, 0, 15).astype(cp.uint8).reshape(r, c)
    paq = cp.ascontiguousarray((q[:, 0::2] | (q[:, 1::2] << 4)).astype(cp.uint8))
    deq = ((q.astype(cp.float32) - 8).reshape(r, c // G, G) * s.astype(cp.float32)[..., None]).reshape(r, c)
    return paq, cp.ascontiguousarray(s), deq
COPIAS, REF = [], None
for b in range(NB):
    Qg, Sg, Dg = comprimir(rs.standard_normal((I, H), dtype=cp.float32) * 0.02)
    Qu, Su, Du = comprimir(rs.standard_normal((I, H), dtype=cp.float32) * 0.02)
    Qd, Sd, Dd = comprimir(rs.standard_normal((H, I), dtype=cp.float32) * 0.02)
    COPIAS.append((Qg, Sg, Qu, Su, Qd, Sd))
    if b == 0:
        xf = x.astype(cp.float32)
        xn = ((xf * (1.0 / cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * gam).astype(cp.float32)
        g = (Dg @ xn).astype(cp.float16).astype(cp.float32); u = (Du @ xn).astype(cp.float16).astype(cp.float32)
        hh = (g / (1 + cp.exp(-g)) * u).astype(cp.float16).astype(cp.float32)
        REF = (Dd @ hh).astype(cp.float16).astype(cp.float32) + xf
    del Dg, Du, Dd
BYTES = sum(a.nbytes for a in COPIAS[0])

PLANTILLA = r'''
#include <cuda_fp16.h>
#define TPR {TPR}
#define NW {NW}
__device__ __forceinline__ float p8(unsigned w, float e, float4 a, float4 b){
  return e * ((float)((int)( w        & 15u) - 8) * a.x + (float)((int)((w >> 4)  & 15u) - 8) * a.y
            + (float)((int)((w >> 8)  & 15u) - 8) * a.z + (float)((int)((w >> 12) & 15u) - 8) * a.w
            + (float)((int)((w >> 16) & 15u) - 8) * b.x + (float)((int)((w >> 20) & 15u) - 8) * b.y
            + (float)((int)((w >> 24) & 15u) - 8) * b.z + (float)((int)( w >> 28       ) - 8) * b.w); }
__device__ __forceinline__ void carga(const unsigned* q, int c, unsigned* w){
#if NW == 1
  w[0] = q[c];
#elif NW == 2
  uint2 v = ((const uint2*)q)[c]; w[0] = v.x; w[1] = v.y;
#else
  uint4 v = ((const uint4*)q)[c]; w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
#endif
}
__device__ __forceinline__ float suma(float v){
  #pragma unroll
  for (int o = TPR/2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o, TPR); return v; }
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
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= I) return;
  int nw = H / 8, nc = nw / NW; float ag = 0.f, au = 0.f;
  const unsigned* qg = Qg + (size_t)fila*nw; const unsigned* qu = Qu + (size_t)fila*nw;
  const __half* sg = Sg + (size_t)fila*(H/32); const __half* su = Su + (size_t)fila*(H/32);
  #pragma unroll {UNR}
  for (int c = l; c < nc; c += TPR){
    unsigned wg[NW], wu[NW]; carga(qg, c, wg); carga(qu, c, wu);
    #pragma unroll
    for (int k = 0; k < NW; k++){ int wi = c*NW + k; float4 a = xn4[2*wi], b = xn4[2*wi+1];
      ag += p8(wg[k], __half2float(sg[wi >> 2]), a, b); au += p8(wu[k], __half2float(su[wi >> 2]), a, b); } }
  ag = suma(ag); au = suma(au);
  if (l == 0){ float g2 = __half2float(__float2half(ag)), u2 = __half2float(__float2half(au)); h[fila] = __float2half(g2 / (1.f + __expf(-g2)) * u2); }
}
extern "C" __global__ void k2q(const unsigned* __restrict__ Qd, const __half* __restrict__ Sd, const __half* __restrict__ h,
                               const __half* __restrict__ x, float* __restrict__ y, int H, int I){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= H) return;
  int nw = I / 8, nc = nw / NW; float a = 0.f;
  const unsigned* q = Qd + (size_t)fila*nw; const __half* sd = Sd + (size_t)fila*(I/32); const uint4* h8 = (const uint4*)h;
  #pragma unroll {UNR}
  for (int c = l; c < nc; c += TPR){
    unsigned w[NW]; carga(q, c, w);
    #pragma unroll
    for (int k = 0; k < NW; k++){ int wi = c*NW + k; uint4 v = h8[wi]; const __half2* p = (const __half2*)&v;
      float2 f0 = __half22float2(p[0]), f1 = __half22float2(p[1]), f2 = __half22float2(p[2]), f3 = __half22float2(p[3]);
      a += p8(w[k], __half2float(sd[wi >> 2]), make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y)); } }
  a = suma(a);
  if (l == 0) y[fila] = __half2float(__float2half(a)) + __half2float(x[fila]);
}'''
hbuf = cp.empty(I, cp.float16); ybuf = cp.empty(H, cp.float32)
print('Tarjeta:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
print(f'Pesos por bloque: {BYTES/1e6:.1f} MB | {NB} bloques distintos que se turnan ({NB*BYTES/1e6:.0f} MB) | referencia Ollama: 130 GB/s')
print('variante | hilos/fila | bytes/hilo | hilos/grupo | desenrollar | ms/bloque | GB/s | resultado')
filas = []
for n, (tpr, vb, blk, unr) in enumerate(itertools.product((8, 16, 32), (4, 8, 16), (128, 256), (1, 2)), 1):
    try:
        mod = cp.RawModule(code=PLANTILLA.replace('{TPR}', str(tpr)).replace('{NW}', str(vb // 4)).replace('{UNR}', str(unr)), options=('-std=c++14',))
        k1q, k2q = mod.get_function('k1q'), mod.get_function('k2q')
        def correr(i):
            Qg, Sg, Qu, Su, Qd, Sd = COPIAS[i % NB]
            k1q(((I*tpr + blk - 1)//blk,), (blk,), (x, gam, Qg, Sg, Qu, Su, hbuf, np.int32(H), np.int32(I), np.float32(EPS)), shared_mem=H*4)
            k2q(((H*tpr + blk - 1)//blk,), (blk,), (Qd, Sd, hbuf, x, ybuf, np.int32(H), np.int32(I)))
        correr(0); cp.cuda.Stream.null.synchronize()
        dif = float(cp.max(cp.abs(REF - ybuf)) / cp.max(cp.abs(REF)))
        for i in range(16): correr(i)
        e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
        for i in range(REP): correr(i)
        e1.record(); e1.synchronize(); ms = cp.cuda.get_elapsed_time(e0, e1) / REP
        ok = dif < 1e-3
        filas.append((n, tpr, vb, blk, unr, ms, BYTES/ms/1e6, ok, dif))
        print(f'{n:2d} | {tpr:2d} | {vb:2d} | {blk} | {unr} | {ms:.4f} | {BYTES/ms/1e6:5.0f} | {"OK" if ok else "DISTINTO %.1e" % dif}', flush=True)
    except Exception as e:
        print(f'{n:2d} | {tpr} | {vb} | {blk} | {unr} | ERROR: {str(e)[:120]}', flush=True)
np.savetxt('barrido_q4.csv', np.array([f[:7] for f in filas]), delimiter=',', header='variante,hilos_fila,bytes_hilo,hilos_grupo,desenrollar,ms_bloque,GBs', comments='', fmt='%.5g')
buenas = sorted([f for f in filas if f[7]], key=lambda f: f[5])
if buenas:
    b = buenas[0]
    print(f'\nMEJOR: variante {b[0]} (hilos/fila {b[1]}, bytes/hilo {b[2]}, hilos/grupo {b[3]}, desenrollar {b[4]}): {b[5]:.4f} ms por bloque, {b[6]:.0f} GB/s')
    print(f'28 bloques MLP: {28*b[5]:.2f} ms por palabra | Ollama, modelo completo: 7.6 ms por palabra (130 GB/s)')
    print('PEOR correcta: variante %d con %.0f GB/s' % (buenas[-1][0], buenas[-1][6]))
