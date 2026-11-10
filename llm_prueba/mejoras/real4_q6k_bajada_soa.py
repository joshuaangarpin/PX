"""Mejora de Claude (9 nov 2026, 02:xx Quebec): bajada REAL Q6_K con los bytes reordenados al cargar.

Idea: el superbloque Q6_K mide 210 bytes, que no es multiplo de 4 ni de 16. Por eso real2 (y tambien
llama.cpp en CUDA, get_int_b2) lee de 2 en 2 bytes. Aqui, al cargar, los mismos bytes se separan en
4 tablas alineadas (ql 128 B, qh 64 B, escalas 16 B, d 2 B por superbloque). No se cambia ni se pierde
ningun bit: misma precision que Ollama. Se leen exactamente los mismos 210 bytes por superbloque,
pero con lecturas de 16 bytes (uint4) en vez de 2.
Compara con mejora_real2_q6k_bajada. Comprobacion: la misma cuenta float64 de piezas_k (err < 1e-4).
No cambia piezas.py, piezas_v2.py, piezas_k.py ni piezas_k2.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cupy as cp
import piezas_k

SRC = r"""
#include <cuda_fp16.h>
#define TPR {TPR}
#define NR {NR}
extern "C" __global__ void q6k_soa(const uint4* __restrict__ QL, const uint4* __restrict__ QH,
                                   const uint2* __restrict__ SC, const __half* __restrict__ D,
                                   const float* __restrict__ x, float* __restrict__ y, int R, int nsb){
  int g = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  int f0 = g * NR; float a[NR];
  #pragma unroll
  for (int r = 0; r < NR; r++) a[r] = 0.f;
  if (f0 < R){
    for (int u = l; u < nsb * 4; u += TPR){
      int sb = u >> 2, h = (u >> 1) & 1, gg = u & 1;
      const float4* xv = (const float4*)(x + sb * 256 + 128 * h + 16 * gg);
      float xs[64];
      #pragma unroll
      for (int c = 0; c < 4; c++){
        #pragma unroll
        for (int k = 0; k < 4; k++){
          float4 v = xv[8 * c + k];
          xs[16 * c + 4 * k] = v.x; xs[16 * c + 4 * k + 1] = v.y; xs[16 * c + 4 * k + 2] = v.z; xs[16 * c + 4 * k + 3] = v.w;
        }
      }
      #pragma unroll
      for (int r = 0; r < NR; r++){
        if (f0 + r < R){
          size_t idx = (size_t)(f0 + r) * nsb + sb;
          uint4 A = QL[idx * 8 + 4 * h + gg];        // ql[64h + 16gg .. +15]
          uint4 B = QL[idx * 8 + 4 * h + 2 + gg];    // ql[64h + 32 + 16gg .. +15]
          uint4 H = QH[idx * 4 + 2 * h + gg];        // qh[32h + 16gg .. +15]
          uint2 S = SC[idx * 2 + h];                 // escalas[8h .. 8h+7]
          unsigned aw[4] = {A.x, A.y, A.z, A.w}, bw[4] = {B.x, B.y, B.z, B.w}, hw[4] = {H.x, H.y, H.z, H.w};
          float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
          #pragma unroll
          for (int w = 0; w < 4; w++){
            #pragma unroll
            for (int e = 0; e < 4; e++){
              int t = 4 * w + e;
              int L0 = (aw[w] >> (8 * e)) & 255, L1 = (bw[w] >> (8 * e)) & 255, hh = (hw[w] >> (8 * e)) & 255;
              s1 += (float)(((L0 & 15) | ((hh & 3) << 4)) - 32) * xs[t];
              s2 += (float)(((L1 & 15) | (((hh >> 2) & 3) << 4)) - 32) * xs[16 + t];
              s3 += (float)(((L0 >> 4) | (((hh >> 4) & 3) << 4)) - 32) * xs[32 + t];
              s4 += (float)(((L1 >> 4) | (((hh >> 6) & 3) << 4)) - 32) * xs[48 + t];
            }
          }
          float c0 = (float)(signed char)((S.x >> (8 * gg)) & 255u);
          float c2 = (float)(signed char)((S.x >> (8 * (gg + 2))) & 255u);
          float c4 = (float)(signed char)((S.y >> (8 * gg)) & 255u);
          float c6 = (float)(signed char)((S.y >> (8 * (gg + 2))) & 255u);
          a[r] += __half2float(D[idx]) * (c0 * s1 + c2 * s2 + c4 * s3 + c6 * s4);
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < NR; r++){
    #pragma unroll
    for (int o = TPR / 2; o > 0; o >>= 1) a[r] += __shfl_down_sync(0xffffffff, a[r], o, TPR);
    if (l == 0 && f0 + r < R) y[f0 + r] = a[r];
  }
}
"""
EJES = {'hilos_fila': [2, 4, 8, 16, 32], 'hilos_grupo': [64, 128, 256], 'filas': [1, 2, 4]}
_MODS = {}


def _nucleo(tpr, nr):
    if (tpr, nr) not in _MODS:
        m = cp.RawModule(code=SRC.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[(tpr, nr)] = m.get_function('q6k_soa')
    return _MODS[(tpr, nr)]


def reordenar(crudo_gpu):
    """Separa los superbloques de 210 bytes en 4 tablas alineadas. Sin perdida: solo cambia el orden."""
    b = crudo_gpu.reshape(-1, 210)
    ql = cp.ascontiguousarray(b[:, 0:128])
    qh = cp.ascontiguousarray(b[:, 128:192])
    sc = cp.ascontiguousarray(b[:, 192:208])
    d = cp.ascontiguousarray(b[:, 208:210])
    return ql, qh, sc, d


class PiezaQ6Soa(piezas_k.PiezaK):
    def __init__(self, nombre, tensores, por_palabra, compara_con):
        super().__init__(nombre, tensores, por_palabra)
        if self.tipo != 'Q6_K':
            raise ValueError(f'se esperaba Q6_K y llego {self.tipo}')
        self.ejes, self.compara_con = EJES, compara_con
        self.tablas = [reordenar(c) for c in self.copias]
        # comprobacion de que el reordenado no perdio nada (mismos bytes, otro orden)
        ql, qh, sc, d = self.tablas[0]
        junto = cp.concatenate([ql, qh, sc, d], axis=1).reshape(-1)
        if not bool(cp.all(junto == self.copias[0])):
            raise ValueError('el reordenado no coincide byte a byte con el original')
        self.copias = None                     # libera la memoria de las copias originales
        cp.get_default_memory_pool().free_all_blocks()

    def medir(self, cfg, rep=100):
        tpr, blk, nr = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['filas']
        k = _nucleo(tpr, nr)
        grupos = (self.R + nr - 1) // nr
        grid = ((grupos * tpr + blk - 1) // blk,)
        def correr(i):
            ql, qh, sc, d = self.tablas[i % self.n]
            k(grid, (blk,), (ql, qh, sc, d, self.x, self.y, np.int32(self.R), np.int32(self.nsb)))
        self.y.fill(0); correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y)) / cp.max(cp.abs(self.ref)))
        for i in range(8): correr(i)
        e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
        for i in range(rep): correr(i)
        e1.record(); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        return ms, self.bytes / ms / 1e6, err, err < 1e-4


def crear():
    try:
        return PiezaQ6Soa('real4_q6k_bajada_soa', [f'blk.{i}.ffn_down.weight' for i in (0, 1, 5, 6, 7, 8, 9, 10)],
                          14, 'mejora_real2_q6k_bajada')
    except Exception as e:
        return piezas_k.PiezaFallida('real4_q6k_bajada_soa', e)
