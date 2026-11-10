"""PIEZAS de Qwen2.5-1.5B para el bucle de noche de la PX-IA: cada pieza sabe prepararse, comprobarse y medirse.
Mismos nucleos que ya pasaron en autoajuste_noche.py + un nucleo generico de 4 bits para Q,K,V, salida y capa final.
Todas se miden de forma honesta (copias distintas que suman mas que la cache L2 de 24 MB)."""
import numpy as np, cupy as cp
rs = cp.random.RandomState(7)
G, EPS, H, I = 32, 1e-6, 1536, 8960
NQ, NKV, D = 12, 2, 128; GQ = NQ // NKV
def comprimir(W):
    r, c = W.shape; Wg_ = W.reshape(r, c // G, G)
    s = cp.maximum(cp.abs(Wg_).max(axis=2) / 7.0, 1e-12).astype(cp.float16)
    q = cp.clip(cp.rint(Wg_ / s.astype(cp.float32)[..., None]) + 8, 0, 15).astype(cp.uint8).reshape(r, c)
    paq = cp.ascontiguousarray((q[:, 0::2] | (q[:, 1::2] << 4)).astype(cp.uint8))
    deq = ((q.astype(cp.float32) - 8).reshape(r, c // G, G) * s.astype(cp.float32)[..., None]).reshape(r, c)
    return paq, cp.ascontiguousarray(s), deq
def cronometro(correr, rep):
    for i in range(8): correr(i)
    e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
    for i in range(rep): correr(i)
    e1.record(); e1.synchronize(); return cp.cuda.get_elapsed_time(e0, e1) / rep

MLP_SRC = r"""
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
extern "C" __global__ void norma(const __half* __restrict__ x, const __half* __restrict__ gam, float* __restrict__ xn, int H, float eps){
  __shared__ float red[32]; float s = 0.f;
  for (int k = threadIdx.x; k < H; k += blockDim.x){ float v = __half2float(x[k]); s += v*v; }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32){ float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o); if (threadIdx.x == 0) red[0] = rsqrtf(t / H + eps); }
  __syncthreads(); float r = red[0];
  for (int k = threadIdx.x; k < H; k += blockDim.x)
    xn[k] = __half2float(__float2half(__half2float(__float2half(__half2float(x[k]) * r)) * __half2float(gam[k])));
}
extern "C" __global__ void k1q(const __half* __restrict__ x, const __half* __restrict__ gam, const float* __restrict__ xng,
    const unsigned* __restrict__ Qg, const __half* __restrict__ Sg, const unsigned* __restrict__ Qu, const __half* __restrict__ Su,
    __half* __restrict__ h, int H, int I, float eps, int norma_aparte){
  extern __shared__ float4 xn4[]; float* xn = (float*)xn4; __shared__ float red[32];
  if (norma_aparte){ for (int k = threadIdx.x; k < H; k += blockDim.x) xn[k] = xng[k]; }
  else {
    float s = 0.f;
    for (int k = threadIdx.x; k < H; k += blockDim.x){ float v = __half2float(x[k]); s += v*v; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32){ float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
      for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o); if (threadIdx.x == 0) red[0] = rsqrtf(t / H + eps); }
    __syncthreads(); float r = red[0];
    for (int k = threadIdx.x; k < H; k += blockDim.x)
      xn[k] = __half2float(__float2half(__half2float(__float2half(__half2float(x[k]) * r)) * __half2float(gam[k])));
  }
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
}"""

ATT_SRC = r"""
#include <cuda_fp16.h>
#define GQ 6
#define D 128
#define NKV 2
// bloque = (grupo KV, trozo de la conversacion); un warp por palabra a la vez; cada hilo lleva 4 dimensiones.
// K y V se leen UNA vez para las 6 cabezas que comparten grupo (ahorro de la forma PX: todo dentro, sin volver).
extern "C" __global__ void att1(const __half* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                                float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po, int L, int C, float esc){
  int kv = blockIdx.x, trozo = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  float qv[GQ][4], m[GQ], l[GQ], o[GQ][4];
  #pragma unroll
  for (int g = 0; g < GQ; g++){ m[g] = -1e30f; l[g] = 0.f;
    #pragma unroll
    for (int d = 0; d < 4; d++){ qv[g][d] = __half2float(q[(kv*GQ + g)*D + lane*4 + d]) * esc; o[g][d] = 0.f; } }
  int ini = trozo * C, fin = min(L, ini + C);
  for (int p = ini + w; p < fin; p += nw){
    uint2 kk = *(const uint2*)(K + ((size_t)p*NKV + kv)*D + lane*4), vv = *(const uint2*)(V + ((size_t)p*NKV + kv)*D + lane*4);
    float2 k0 = __half22float2(*(__half2*)&kk.x), k1 = __half22float2(*(__half2*)&kk.y);
    float2 v0 = __half22float2(*(__half2*)&vv.x), v1 = __half22float2(*(__half2*)&vv.y);
    #pragma unroll
    for (int g = 0; g < GQ; g++){
      float s = qv[g][0]*k0.x + qv[g][1]*k0.y + qv[g][2]*k1.x + qv[g][3]*k1.y;
      for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
      float mn = fmaxf(m[g], s), a = __expf(m[g] - mn), b = __expf(s - mn);
      l[g] = l[g]*a + b; o[g][0] = o[g][0]*a + b*v0.x; o[g][1] = o[g][1]*a + b*v0.y; o[g][2] = o[g][2]*a + b*v1.x; o[g][3] = o[g][3]*a + b*v1.y; m[g] = mn; } }
  extern __shared__ float sh[];           // por warp: m[GQ], l[GQ], o[GQ][D]
  float* yo = sh + w*(GQ*2 + GQ*D);
  #pragma unroll
  for (int g = 0; g < GQ; g++){ if (lane == 0){ yo[g] = m[g]; yo[GQ + g] = l[g]; }
    #pragma unroll
    for (int d = 0; d < 4; d++) yo[2*GQ + g*D + lane*4 + d] = o[g][d]; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < GQ*D; idx += blockDim.x){
    int g = idx / D, d = idx % D; float M = -1e30f;
    for (int ww = 0; ww < nw; ww++) M = fmaxf(M, sh[ww*(GQ*2 + GQ*D) + g]);
    float LL = 0.f, OO = 0.f;
    for (int ww = 0; ww < nw; ww++){ float* s2 = sh + ww*(GQ*2 + GQ*D); float a = __expf(s2[g] - M); LL += s2[GQ + g]*a; OO += s2[2*GQ + g*D + d]*a; }
    size_t base = ((size_t)trozo*NKV*GQ + kv*GQ + g);
    po[base*D + d] = OO; if (d == 0){ pm[base] = M; pl[base] = LL; } }
}
extern "C" __global__ void att2(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                                float* __restrict__ out, int ntrozos){
  int hq = blockIdx.x, d = threadIdx.x; float M = -1e30f;
  for (int t = 0; t < ntrozos; t++) M = fmaxf(M, pm[(size_t)t*NKV*GQ + hq]);
  float LL = 0.f, OO = 0.f;
  for (int t = 0; t < ntrozos; t++){ size_t b = (size_t)t*NKV*GQ + hq; float a = __expf(pm[b] - M); LL += pl[b]*a; OO += po[b*D + d]*a; }
  out[hq*D + d] = OO / LL;
}"""


GEMV_SRC = r"""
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
extern "C" __global__ void gemv4(const unsigned* __restrict__ Q, const __half* __restrict__ S, const __half* __restrict__ x,
                                 __half* __restrict__ y, int R, int C){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= R) return;
  int nw = C / 8, nc = nw / NW; float a = 0.f;
  const unsigned* q = Q + (size_t)fila*nw; const __half* s = S + (size_t)fila*(C/32); const uint4* x8 = (const uint4*)x;
  #pragma unroll {UNR}
  for (int c = l; c < nc; c += TPR){
    unsigned w[NW]; carga(q, c, w);
    #pragma unroll
    for (int k = 0; k < NW; k++){ int wi = c*NW + k; uint4 v = x8[wi]; const __half2* p = (const __half2*)&v;
      float2 f0 = __half22float2(p[0]), f1 = __half22float2(p[1]), f2 = __half22float2(p[2]), f3 = __half22float2(p[3]);
      a += p8(w[k], __half2float(s[wi >> 2]), make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y)); } }
  #pragma unroll
  for (int o = TPR/2; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o, TPR);
  if (l == 0) y[fila] = __float2half(a);
}"""
GEMV_EJES = {'hilos_fila': [4, 8, 16, 32], 'bytes_hilo': [4, 8, 16], 'hilos_grupo': [64, 128, 256, 512], 'desenrollar': [1, 2, 4]}
MLP_EJES = {'hilos_fila': [4, 8, 16, 32], 'bytes_hilo': [4, 8, 16], 'hilos_grupo': [64, 128, 256, 512], 'desenrollar': [1, 2, 4], 'norma_aparte': [0, 1]}
ATT_EJES = {'warps_bloque': [1, 2, 4, 8], 'trozo': [32, 64, 128, 256, 512, 1024]}
_MODS = {}
def _modulo(src, cfg, nombres):
    key = (id(src), cfg['hilos_fila'], cfg['bytes_hilo'], cfg['desenrollar'])
    if key not in _MODS:
        c = src.replace('{TPR}', str(cfg['hilos_fila'])).replace('{NW}', str(cfg['bytes_hilo'] // 4)).replace('{UNR}', str(cfg['desenrollar']))
        m = cp.RawModule(code=c, options=('-std=c++14',)); _MODS[key] = tuple(m.get_function(n) for n in nombres)
    return _MODS[key]

class PiezaGemv:
    """multiplicacion de matriz de 4 bits por vector: Q,K,V juntos (2048 x 1536), salida de la atencion (1536 x 1536), capa final (151936 x 1536)."""
    def __init__(self, nombre, R, C, por_palabra):
        self.nombre, self.R, self.C, self.por_palabra, self.ejes = nombre, R, C, por_palabra, GEMV_EJES
        bytes1 = R * C // 2 + R * (C // 32) * 2
        self.n = max(1, int(np.ceil(100e6 / bytes1)))           # copias hasta pasar 100 MB (la cache es de 24 MB)
        self.x = rs.standard_normal(C, dtype=cp.float32).astype(cp.float16); self.copias = []
        xf = self.x.astype(cp.float32)
        for k in range(self.n):
            Qs, Ss, refs = [], [], []
            for r0 in range(0, R, 16384):                       # por trozos: la capa final (151 936 filas) no cabe entera en float32
                Q, S, Dq = comprimir(rs.standard_normal((min(16384, R - r0), C), dtype=cp.float32) * 0.02)
                Qs.append(Q); Ss.append(S)
                if k == 0: refs.append((Dq @ xf).astype(cp.float16).astype(cp.float32))
                del Dq
            self.copias.append((cp.ascontiguousarray(cp.concatenate(Qs)), cp.ascontiguousarray(cp.concatenate(Ss))))
            if k == 0: self.ref = cp.concatenate(refs)
            del Qs, Ss; cp.get_default_memory_pool().free_all_blocks()
        self.bytes = sum(a.nbytes for a in self.copias[0]); self.y = cp.empty(R, cp.float16)
    def medir(self, cfg, rep=100):
        (k,) = _modulo(GEMV_SRC, cfg, ('gemv4',)); tpr, blk = cfg['hilos_fila'], cfg['hilos_grupo']
        def correr(i):
            Q, S = self.copias[i % self.n]
            k(((self.R*tpr + blk - 1)//blk,), (blk,), (Q, S, self.x, self.y, np.int32(self.R), np.int32(self.C)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y.astype(cp.float32))) / cp.max(cp.abs(self.ref)))
        ms = cronometro(correr, rep); return ms, self.bytes / ms / 1e6, err, err < 2e-3

class PiezaMLP:
    """bloque MLP completo de 4 bits (norma + compuerta y subida + SiLU + bajada + suma), 28 por palabra."""
    def __init__(self):
        self.nombre, self.ejes, self.por_palabra, self.n = 'mlp', MLP_EJES, 28, 8
        self.gam = (1 + 0.1 * rs.standard_normal(H, dtype=cp.float32)).astype(cp.float16)
        self.x = rs.standard_normal(H, dtype=cp.float32).astype(cp.float16); self.copias = []
        for b in range(self.n):
            Qg, Sg, Dg = comprimir(rs.standard_normal((I, H), dtype=cp.float32) * 0.02)
            Qu, Su, Du = comprimir(rs.standard_normal((I, H), dtype=cp.float32) * 0.02)
            Qd, Sd, Dd = comprimir(rs.standard_normal((H, I), dtype=cp.float32) * 0.02)
            self.copias.append((Qg, Sg, Qu, Su, Qd, Sd))
            if b == 0:
                xf = self.x.astype(cp.float32)
                xn = ((xf * (1.0 / cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * self.gam).astype(cp.float32)
                g = (Dg @ xn).astype(cp.float16).astype(cp.float32); u = (Du @ xn).astype(cp.float16).astype(cp.float32)
                hh = (g / (1 + cp.exp(-g)) * u).astype(cp.float16).astype(cp.float32)
                self.ref = (Dd @ hh).astype(cp.float16).astype(cp.float32) + xf
            del Dg, Du, Dd
        self.bytes = sum(a.nbytes for a in self.copias[0])
        self.h = cp.empty(I, cp.float16); self.y = cp.empty(H, cp.float32); self.xng = cp.empty(H, cp.float32)
    def medir(self, cfg, rep=100):
        kn, k1, k2 = _modulo(MLP_SRC, cfg, ('norma', 'k1q', 'k2q')); tpr, blk, na = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['norma_aparte']
        def correr(i):
            Qg, Sg, Qu, Su, Qd, Sd = self.copias[i % self.n]
            if na: kn((1,), (256,), (self.x, self.gam, self.xng, np.int32(H), np.float32(EPS)))
            k1(((I*tpr + blk - 1)//blk,), (blk,), (self.x, self.gam, self.xng, Qg, Sg, Qu, Su, self.h, np.int32(H), np.int32(I), np.float32(EPS), np.int32(na)), shared_mem=H*4)
            k2(((H*tpr + blk - 1)//blk,), (blk,), (Qd, Sd, self.h, self.x, self.y, np.int32(H), np.int32(I)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y)) / cp.max(cp.abs(self.ref)))
        ms = cronometro(correr, rep); return ms, self.bytes / ms / 1e6, err, err < 1e-3

_ATT = None
class PiezaAtencion:
    """atencion de una capa con memoria de la conversacion de L palabras (12 cabezas, 2 grupos KV, dimension 128), 28 por palabra."""
    def __init__(self, L):
        global _ATT
        if _ATT is None:
            m = cp.RawModule(code=ATT_SRC, options=('-std=c++14',)); _ATT = (m.get_function('att1'), m.get_function('att2'))
        self.nombre, self.ejes, self.por_palabra, self.L, self.n = f'atencion{L}', ATT_EJES, 28, L, 28
        self.copias = [(rs.standard_normal((L, NKV, D), dtype=cp.float32).astype(cp.float16),
                        rs.standard_normal((L, NKV, D), dtype=cp.float32).astype(cp.float16)) for _ in range(self.n)]
        self.q = rs.standard_normal((NQ, D), dtype=cp.float32).astype(cp.float16)
        K, V = self.copias[0]; Kf, Vf, qf = K.astype(cp.float32), V.astype(cp.float32), self.q.astype(cp.float32)
        self.ref = cp.empty((NQ, D), cp.float32)
        for hq in range(NQ):
            kv = hq // GQ; s = (Kf[:, kv, :] @ qf[hq]) / np.sqrt(D); p = cp.exp(s - s.max()); p /= p.sum(); self.ref[hq] = p @ Vf[:, kv, :]
        self.bytes = K.nbytes * 2; self.out = cp.empty((NQ, D), cp.float32)
    def medir(self, cfg, rep=100):
        att1, att2 = _ATT; L, C, nwp = self.L, cfg['trozo'], cfg['warps_bloque']; nt = (L + C - 1) // C
        pm = cp.empty(nt*NQ, cp.float32); pl = cp.empty(nt*NQ, cp.float32); po = cp.empty(nt*NQ*D, cp.float32)
        def correr(i):
            K, V = self.copias[i % self.n]
            att1((NKV, nt), (32*nwp,), (self.q, K, V, pm, pl, po, np.int32(L), np.int32(C), np.float32(1/np.sqrt(D))), shared_mem=nwp*(GQ*2 + GQ*D)*4)
            att2((NQ,), (D,), (pm, pl, po, self.out, np.int32(nt)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.out)) / cp.max(cp.abs(self.ref)))
        ms = cronometro(correr, rep); return ms, self.bytes / ms / 1e6, err, err < 2e-3

def crear(nombre):
    if nombre == 'mlp': return PiezaMLP()
    if nombre == 'qkv': return PiezaGemv('qkv', 2048, 1536, 28)
    if nombre == 'salida_atencion': return PiezaGemv('salida_atencion', 1536, 1536, 28)
    if nombre == 'capa_final': return PiezaGemv('capa_final', 151936, 1536, 1)
    if nombre.startswith('atencion'): return PiezaAtencion(int(nombre[8:]))
    raise ValueError(nombre)
TODAS = ['mlp', 'qkv', 'salida_atencion', 'capa_final', 'atencion512', 'atencion1024', 'atencion2048', 'atencion4096', 'atencion8192']
