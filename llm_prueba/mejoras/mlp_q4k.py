"""MEJORA (Claude, 9 nov 2026 ~00:15 Quebec): bloque MLP completo en formato tipo Q4_K (4 bits CON minimo), como Ollama.
Por que: la PX guarda los pesos como Q4_0 (escala sola, simetrico). Ollama (Q4_K_M) usa Q4_K: escala Y minimo por grupo de 32.
Medido por llama.cpp en LLaMA-3-8B (tools/perplexity/README.md): KLD contra fp16 = 0,072 con Q4_0 y 0,031 con Q4_K_M
(Q4_0 se equivoca ~2 veces mas). Ademas, en Q4_K_M la mitad de los ffn_down (14 de 28 capas en Qwen2.5) van en Q6_K.
Formato aqui (4,625 bits/peso, Q4_K oficial = 4,5): por grupo de 32 pesos: 32 nibbles (16 B) + escala uint8 + minimo uint8;
por super-bloque de 256: d y dmin en fp16.  peso = d*esc*q - dmin*mn, q = 0..15. Escalas de 8 bits (Q4_K usa 6) = igual o mas preciso.
La cuenta: suma(peso*x) = d*esc*suma(q*x) - dmin*mn*suma(x).
Igual que piezas.PiezaMLP: norma RMS + compuerta y subida + SiLU + bajada + suma residual. Se compara con mlp (Q4_0).
Lee ~3 % mas bytes y hace un poco mas de cuentas: es posible que SE RETIRE por velocidad; el dato que importa es su ms
(costo real de tener la precision de 4 bits de Ollama). No cambia piezas.py ni piezas_v2.py."""
import numpy as np, cupy as cp
from piezas import cronometro, comprimir

H, I, EPS, G, SB = 1536, 8960, 1e-6, 32, 256
SRC = r"""
#include <cuda_fp16.h>
#define TPR {TPR}
__device__ __forceinline__ float punto(const uint4* __restrict__ Q, const unsigned short* __restrict__ SM,
                                       const __half2* __restrict__ DD, const uint4* __restrict__ x8, int ng, int l){
  float a = 0.f;
  for (int g = l; g < ng; g += TPR){
    uint4 qq = Q[g]; unsigned sm = SM[g]; float2 dd = __half22float2(DD[g >> 3]);
    unsigned w[4] = {qq.x, qq.y, qq.z, qq.w}; float sq = 0.f, sx = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; k++){
      uint4 v = x8[g*4 + k]; const __half2* p = (const __half2*)&v;
      #pragma unroll
      for (int j = 0; j < 4; j++){
        float2 f = __half22float2(p[j]);
        sq += (float)((w[k] >> (8*j)) & 15u) * f.x + (float)((w[k] >> (8*j + 4)) & 15u) * f.y;
        sx += f.x + f.y;
      }
    }
    a += dd.x * (float)(sm & 255u) * sq - dd.y * (float)(sm >> 8) * sx;
  }
  return a;
}
extern "C" __global__ void norma(const __half* __restrict__ x, const __half* __restrict__ gam, __half* __restrict__ xn, int n, float eps){
  __shared__ float red[32]; float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x){ float v = __half2float(x[i]); s += v*v; }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32){ s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (threadIdx.x == 0) red[0] = s; }
  __syncthreads();
  float r = 1.0f / sqrtf(red[0] / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) xn[i] = __hmul(__float2half(__half2float(x[i]) * r), gam[i]);
}
extern "C" __global__ void k1(const uint4* __restrict__ Qg, const unsigned short* __restrict__ Sg, const __half2* __restrict__ Dg,
                              const uint4* __restrict__ Qu, const unsigned short* __restrict__ Su, const __half2* __restrict__ Du,
                              const __half* __restrict__ xn, __half* __restrict__ h, int R, int C){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= R) return;
  int ng = C / 32; size_t o = (size_t)fila*ng, od = (size_t)fila*(C/256);
  float g = punto(Qg + o, Sg + o, Dg + od, (const uint4*)xn, ng, l);
  float u = punto(Qu + o, Su + o, Du + od, (const uint4*)xn, ng, l);
  #pragma unroll
  for (int s = TPR/2; s > 0; s >>= 1){ g += __shfl_down_sync(0xffffffff, g, s, TPR); u += __shfl_down_sync(0xffffffff, u, s, TPR); }
  if (l == 0){ float gg = __half2float(__float2half(g)), uu = __half2float(__float2half(u));
    h[fila] = __float2half(gg / (1.f + __expf(-gg)) * uu); }
}
extern "C" __global__ void k2(const uint4* __restrict__ Qd, const unsigned short* __restrict__ Sd, const __half2* __restrict__ Dd,
                              const __half* __restrict__ h, const __half* __restrict__ x, float* __restrict__ y, int R, int C){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= R) return;
  int ng = C / 32; size_t o = (size_t)fila*ng;
  float a = punto(Qd + o, Sd + o, Dd + (size_t)fila*(C/256), (const uint4*)h, ng, l);
  #pragma unroll
  for (int s = TPR/2; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffff, a, s, TPR);
  if (l == 0) y[fila] = __half2float(__float2half(a)) + __half2float(x[fila]);
}"""
_MODS = {}
def _nucleos(tpr):
    if tpr not in _MODS:
        m = cp.RawModule(code=SRC.replace('{TPR}', str(tpr)), options=('-std=c++14',))
        _MODS[tpr] = tuple(m.get_function(n) for n in ('norma', 'k1', 'k2'))
    return _MODS[tpr]

def comprimir_k(W, xp=cp):
    """W (R x C, C multiplo de 256) -> (nibbles uint8 R x C/2, esc|mn<<8 uint16 R x C/32, d,dmin fp16 R x C/256 x 2, pesos decodificados)."""
    r, c = W.shape; Wg = W.reshape(r, c // G, G).astype(xp.float32)
    lo = xp.minimum(Wg.min(axis=2), 0.0); hi = xp.maximum(Wg.max(axis=2), lo + 1e-12)
    esc_f, mn_f = (hi - lo) / 15.0, -lo                                    # por grupo de 32
    esc_s, mn_s = esc_f.reshape(r, c // SB, SB // G), mn_f.reshape(r, c // SB, SB // G)
    d = xp.maximum(esc_s.max(axis=2) / 255.0, 1e-12).astype(xp.float16)    # por super-bloque de 256
    dm = xp.maximum(mn_s.max(axis=2) / 255.0, 1e-12).astype(xp.float16)
    df, dmf = d.astype(xp.float32)[..., None], dm.astype(xp.float32)[..., None]
    esc = xp.clip(xp.rint(esc_s / df), 1, 255).astype(xp.uint8)
    mn = xp.clip(xp.rint(mn_s / dmf), 0, 255).astype(xp.uint8)
    e_ef = (df * esc.astype(xp.float32)).reshape(r, c // G); m_ef = (dmf * mn.astype(xp.float32)).reshape(r, c // G)
    q = xp.clip(xp.rint((Wg + m_ef[..., None]) / e_ef[..., None]), 0, 15).astype(xp.uint8).reshape(r, c)
    paq = xp.ascontiguousarray((q[:, 0::2] | (q[:, 1::2] << 4)).astype(xp.uint8))
    sm = xp.ascontiguousarray((esc.reshape(r, c // G).astype(xp.uint16) | (mn.reshape(r, c // G).astype(xp.uint16) << 8)))
    dd = xp.ascontiguousarray(xp.stack([d, dm], axis=2))
    deq = (q.astype(xp.float32).reshape(r, c // G, G) * e_ef[..., None] - m_ef[..., None]).reshape(r, c)
    return paq, sm, dd, deq

class MLPQ4K:
    def __init__(self):
        self.nombre, self.por_palabra, self.compara_con = 'mlp_q4k', 28, 'mlp'
        self.ejes = {'hilos_fila': [4, 8, 16, 32], 'hilos_grupo': [64, 128, 256, 512]}
        rs = cp.random.RandomState(13); self.n = 8                         # 8 copias ~190 MB > cache L2 de 24 MB
        self.gam = (1 + 0.1 * rs.standard_normal(H, dtype=cp.float32)).astype(cp.float16)
        self.x = rs.standard_normal(H, dtype=cp.float32).astype(cp.float16); self.copias = []
        for b in range(self.n):
            Wg = rs.standard_normal((I, H), dtype=cp.float32) * 0.02; g4 = comprimir_k(Wg)
            Wu = rs.standard_normal((I, H), dtype=cp.float32) * 0.02; u4 = comprimir_k(Wu)
            Wd = rs.standard_normal((H, I), dtype=cp.float32) * 0.02; d4 = comprimir_k(Wd)
            self.copias.append(g4[:3] + u4[:3] + d4[:3])
            if b == 0:
                # dato aparte (no lo usa el bucle): error de pesos contra fp32, este formato vs Q4_0 de piezas.py
                e_k = float(cp.sqrt(cp.mean((g4[3] - Wg) ** 2)) / cp.sqrt(cp.mean(Wg ** 2)))
                e_0 = float(cp.sqrt(cp.mean((comprimir(Wg)[2] - Wg) ** 2)) / cp.sqrt(cp.mean(Wg ** 2)))
                self.nota = f'error de pesos (RMS relativo): tipo Q4_K {e_k:.4f} | Q4_0 {e_0:.4f}'
                xf = self.x.astype(cp.float32)
                xn = ((xf * (1.0 / cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * self.gam).astype(cp.float32)
                g = (g4[3] @ xn).astype(cp.float16).astype(cp.float32); u = (u4[3] @ xn).astype(cp.float16).astype(cp.float32)
                hh = (g / (1 + cp.exp(-g)) * u).astype(cp.float16).astype(cp.float32)
                self.ref = (d4[3] @ hh).astype(cp.float16).astype(cp.float32) + xf     # la cuenta normal
            del Wg, Wu, Wd, g4, u4, d4; cp.get_default_memory_pool().free_all_blocks()
        self.bytes = sum(a.nbytes for a in self.copias[0])
        self.xn = cp.empty(H, cp.float16); self.h = cp.empty(I, cp.float16); self.y = cp.empty(H, cp.float32)
    def medir(self, cfg, rep=100):
        kn, k1, k2 = _nucleos(cfg['hilos_fila']); tpr, blk = cfg['hilos_fila'], cfg['hilos_grupo']
        def correr(i):
            Qg, Sg, Dg, Qu, Su, Du, Qd, Sd, Dd = self.copias[i % self.n]
            kn((1,), (256,), (self.x, self.gam, self.xn, np.int32(H), np.float32(EPS)))
            k1(((I*tpr + blk - 1)//blk,), (blk,), (Qg, Sg, Dg, Qu, Su, Du, self.xn, self.h, np.int32(I), np.int32(H)))
            k2(((H*tpr + blk - 1)//blk,), (blk,), (Qd, Sd, Dd, self.h, self.x, self.y, np.int32(H), np.int32(I)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y)) / cp.max(cp.abs(self.ref)))   # contra la cuenta normal
        ms = cronometro(correr, rep); return ms, self.bytes / ms / 1e6, err, err < 1e-3

def crear():
    return MLPQ4K()
