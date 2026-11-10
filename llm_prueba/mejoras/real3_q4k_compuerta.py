"""MEJORA real3_q4k_compuerta (Claude, 9 nov 2026 01:20 Quebec).
Misma compuerta REAL Q4_K de Ollama (mismos bytes, sin perder nada) que real2, con 3 cambios:
  1. La entrada x se copia UNA vez por grupo de hilos a memoria compartida (con relleno de 4 floats
     cada 64 para no chocar bancos). En real2 cada hilo guardaba 64 floats de x en registros.
  2. Las sumas de x por trozo de 32 (para el minimo de Q4_K) se calculan una vez por grupo.
  3. Para cada fila se piden primero los 48 bytes (cabecera + 32 bytes de nibbles) y despues se cuenta:
     mas lecturas en vuelo a la vez. Se prueba tambien filas = 8 (ORDENES punto 3).
La entrada sigue en float32 (no se baja a 8 bits): misma precision que real2.
Compara con mejora_real2_q4k_compuerta. No cambia piezas.py, piezas_v2.py, piezas_k.py ni piezas_k2.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cupy as cp
import piezas_k, piezas_k2

SRC = r"""
#include <cuda_fp16.h>
#define TPR {TPR}
#define NR {NR}
__device__ __forceinline__ int px(int i){ return i + ((i >> 6) << 2); }
__device__ __forceinline__ int bt(const uint4 h, int k){
  unsigned w = k < 4 ? h.x : (k < 8 ? h.y : (k < 12 ? h.z : h.w));
  return (int)((w >> ((k & 3) * 8)) & 255u);
}
__device__ __forceinline__ void esc(const uint4 h, int j, int& s, int& m){
  if (j < 4){ s = bt(h, 4 + j) & 63; m = bt(h, 8 + j) & 63; }
  else { s = (bt(h, 8 + j) & 0xF) | ((bt(h, j) >> 6) << 4); m = (bt(h, 8 + j) >> 4) | ((bt(h, 4 + j) >> 6) << 4); }
}
extern "C" __global__ void q4k3(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int R, int nsb){
  extern __shared__ float sm[];
  float* xs = sm;                 // nsb*256 floats con relleno -> nsb*272
  float* su = sm + nsb * 272;     // nsb*8 sumas de 32
  int C = nsb * 256;
  for (int i = threadIdx.x; i < C; i += blockDim.x) xs[px(i)] = x[i];
  __syncthreads();
  for (int i = threadIdx.x; i < nsb * 8; i += blockDim.x){
    float s = 0.f;
    for (int k = 0; k < 32; k++) s += xs[px(i * 32 + k)];
    su[i] = s;
  }
  __syncthreads();
  int g = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  int f0 = g * NR; float a[NR];
  #pragma unroll
  for (int r = 0; r < NR; r++) a[r] = 0.f;
  if (f0 < R){
    size_t fb = (size_t)nsb * 144;
    for (int u = l; u < nsb * 4; u += TPR){
      int sb = u >> 2, p = u & 3;
      uint4 hd[NR], v0[NR], v1[NR];
      #pragma unroll
      for (int r = 0; r < NR; r++){
        if (f0 + r < R){
          const unsigned char* b = W + (size_t)(f0 + r) * fb + (size_t)sb * 144;
          hd[r] = *(const uint4*)b;
          const uint4* q4 = (const uint4*)(b + 16 + p * 32);
          v0[r] = q4[0]; v1[r] = q4[1];
        }
      }
      const float4* xv = (const float4*)(xs + (sb * 4 + p) * 68);
      float slo = su[sb * 8 + 2 * p], shi = su[sb * 8 + 2 * p + 1];
      #pragma unroll
      for (int r = 0; r < NR; r++){
        if (f0 + r < R){
          unsigned w[8] = {v0[r].x, v0[r].y, v0[r].z, v0[r].w, v1[r].x, v1[r].y, v1[r].z, v1[r].w};
          float qlo = 0.f, qhi = 0.f;
          #pragma unroll
          for (int k = 0; k < 8; k++){
            unsigned ww = w[k]; float4 xa = xv[k], xb = xv[k + 8];
            qlo += (float)(ww & 15u) * xa.x + (float)((ww >> 8) & 15u) * xa.y + (float)((ww >> 16) & 15u) * xa.z + (float)((ww >> 24) & 15u) * xa.w;
            qhi += (float)((ww >> 4) & 15u) * xb.x + (float)((ww >> 12) & 15u) * xb.y + (float)((ww >> 20) & 15u) * xb.z + (float)(ww >> 28) * xb.w;
          }
          int s0, m0, s1, m1; esc(hd[r], 2 * p, s0, m0); esc(hd[r], 2 * p + 1, s1, m1);
          float d = __half2float(__ushort_as_half((unsigned short)(hd[r].x & 0xFFFFu)));
          float dm = __half2float(__ushort_as_half((unsigned short)(hd[r].x >> 16)));
          a[r] += d * ((float)s0 * qlo + (float)s1 * qhi) - dm * ((float)m0 * slo + (float)m1 * shi);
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
EJES = {'hilos_fila': [2, 4, 8, 16], 'hilos_grupo': [64, 128, 256], 'filas': [2, 4, 8]}
_MODS = {}


def _nucleo(tpr, nr):
    if (tpr, nr) not in _MODS:
        m = cp.RawModule(code=SRC.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[(tpr, nr)] = m.get_function('q4k3')
    return _MODS[(tpr, nr)]


class PiezaK3(piezas_k2.PiezaK2):
    def __init__(self, nombre, tensores, por_palabra, compara_con):
        super().__init__(nombre, tensores, por_palabra, compara_con)
        if self.tipo != 'Q4_K':
            raise ValueError(f'{nombre}: se esperaba Q4_K y llego {self.tipo}')
        self.ejes = EJES
        self.compartida = (self.nsb * 272 + self.nsb * 8) * 4      # bytes de memoria compartida por grupo

    def medir(self, cfg, rep=100):
        tpr, blk, nr = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['filas']
        k = _nucleo(tpr, nr)
        grupos = (self.R + nr - 1) // nr
        grid = ((grupos * tpr + blk - 1) // blk,)
        def correr(i):
            k(grid, (blk,), (self.copias[i % self.n], self.x, self.y, np.int32(self.R), np.int32(self.nsb)),
              shared_mem=self.compartida)
        self.y.fill(0); correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y)) / cp.max(cp.abs(self.ref)))   # contra la cuenta float64
        for i in range(8): correr(i)
        e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
        for i in range(rep): correr(i)
        e1.record(); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        return ms, self.bytes / ms / 1e6, err, err < 1e-4


def crear():
    nombre = 'real3_q4k_compuerta'
    try:
        return PiezaK3(nombre, [f'blk.{i}.ffn_gate.weight' for i in range(8)], 28, 'mejora_real2_q4k_compuerta')
    except Exception as e:
        return piezas_k.PiezaFallida(nombre, e)
