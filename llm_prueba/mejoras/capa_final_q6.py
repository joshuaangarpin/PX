"""MEJORA (Claude, 9 nov 2026 ~23:15 Quebec): capa_final en 6 bits, como Ollama.
Por que: en el modelo de Ollama (qwen2.5:1.5b Q4_K_M) la capa final / tabla de palabras (token_embd) esta en Q6_K,
no en 4 bits. La PX usa 4 bits ahi = MENOS precision que Ollama. Esta pieza mide el costo honesto de igualar esa precision.
Formato: 6 bits por peso + escala fp16 por grupo de 32 (6,5 bits/peso, igual que Q6_K 6,56). Bits bajos en nibbles (como piezas.py)
y los 2 bits altos aparte (16 por palabra de 32 bits), como ql/qh de Q6_K.
Se compara con capa_final (4 bits): seguramente SE RETIRA por velocidad (lee ~45 % mas bytes); el dato que importa es su ms,
para saber cuanto queda la palabra completa con la misma precision que Ollama. No cambia piezas.py ni piezas_v2.py."""
import numpy as np, cupy as cp
from piezas import cronometro

R, C, G = 151936, 1536, 32
SRC = r"""
#include <cuda_fp16.h>
#define TPR {TPR}
extern "C" __global__ void gemv6(const unsigned* __restrict__ QL, const unsigned* __restrict__ QH, const __half* __restrict__ S,
                                 const __half* __restrict__ x, __half* __restrict__ y, int R, int C){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= R) return;
  int ng = C / 32; float a = 0.f;
  const uint4* ql = (const uint4*)(QL + (size_t)fila*(C/8));
  const uint2* qh = (const uint2*)(QH + (size_t)fila*(C/16));
  const __half* s = S + (size_t)fila*ng; const uint4* x8 = (const uint4*)x;
  for (int g = l; g < ng; g += TPR){
    uint4 lo = ql[g]; uint2 hi = qh[g]; float e = __half2float(s[g]);
    unsigned lw[4] = {lo.x, lo.y, lo.z, lo.w}; unsigned hw[2] = {hi.x, hi.y};
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; k++){
      uint4 v = x8[g*4 + k]; const __half2* p = (const __half2*)&v;
      unsigned h = hw[k >> 1] >> (16 * (k & 1));
      #pragma unroll
      for (int j = 0; j < 4; j++){
        float2 f = __half22float2(p[j]);
        int q0 = (int)(((lw[k] >> (8*j))     & 15u) | (((h >> (4*j))     & 3u) << 4)) - 32;
        int q1 = (int)(((lw[k] >> (8*j + 4)) & 15u) | (((h >> (4*j + 2)) & 3u) << 4)) - 32;
        acc += (float)q0 * f.x + (float)q1 * f.y;
      }
    }
    a += e * acc;
  }
  #pragma unroll
  for (int o = TPR/2; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o, TPR);
  if (l == 0) y[fila] = __float2half(a);
}"""
_MODS = {}
def _nucleo(tpr):
    if tpr not in _MODS:
        _MODS[tpr] = cp.RawModule(code=SRC.replace('{TPR}', str(tpr)), options=('-std=c++14',)).get_function('gemv6')
    return _MODS[tpr]

def comprimir6(W):
    r, c = W.shape; Wg = W.reshape(r, c // G, G)
    s = cp.maximum(cp.abs(Wg).max(axis=2) / 31.0, 1e-12).astype(cp.float16)
    q = cp.clip(cp.rint(Wg / s.astype(cp.float32)[..., None]) + 32, 0, 63).astype(cp.uint8).reshape(r, c)
    lo = q & 15; hi = q >> 4
    ql = cp.ascontiguousarray((lo[:, 0::2] | (lo[:, 1::2] << 4)).astype(cp.uint8))
    qh = cp.ascontiguousarray((hi[:, 0::4] | (hi[:, 1::4] << 2) | (hi[:, 2::4] << 4) | (hi[:, 3::4] << 6)).astype(cp.uint8))
    deq = ((q.astype(cp.float32) - 32).reshape(r, c // G, G) * s.astype(cp.float32)[..., None]).reshape(r, c)
    return ql, qh, cp.ascontiguousarray(s), deq

class CapaFinalQ6:
    def __init__(self):
        self.nombre, self.por_palabra, self.compara_con = 'capa_final_q6', 1, 'capa_final'
        self.ejes = {'hilos_fila': [4, 8, 16, 32], 'hilos_grupo': [64, 128, 256]}
        rs = cp.random.RandomState(11)
        self.x = rs.standard_normal(C, dtype=cp.float32).astype(cp.float16); xf = self.x.astype(cp.float32)
        QL, QH, SS, refs = [], [], [], []
        for r0 in range(0, R, 16384):                       # por trozos (151 936 filas no caben en float32)
            ql, qh, s, dq = comprimir6(rs.standard_normal((min(16384, R - r0), C), dtype=cp.float32) * 0.02)
            QL.append(ql); QH.append(qh); SS.append(s); refs.append((dq @ xf).astype(cp.float16).astype(cp.float32)); del dq
        self.ql, self.qh, self.s = (cp.ascontiguousarray(cp.concatenate(a)) for a in (QL, QH, SS))
        self.ref = cp.concatenate(refs); del QL, QH, SS, refs; cp.get_default_memory_pool().free_all_blocks()
        self.bytes = self.ql.nbytes + self.qh.nbytes + self.s.nbytes   # ~190 MB, una copia ya pasa de la cache de 24 MB
        self.y = cp.empty(R, cp.float16)
    def medir(self, cfg, rep=100):
        k = _nucleo(cfg['hilos_fila']); tpr, blk = cfg['hilos_fila'], cfg['hilos_grupo']
        def correr(i):
            k(((R*tpr + blk - 1)//blk,), (blk,), (self.ql, self.qh, self.s, self.x, self.y, np.int32(R), np.int32(C)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y.astype(cp.float32))) / cp.max(cp.abs(self.ref)))   # contra la cuenta normal
        ms = cronometro(correr, rep); return ms, self.bytes / ms / 1e6, err, err < 2e-3

def crear():
    return CapaFinalQ6()
