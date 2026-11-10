"""PIEZAS K v2: mismos pesos reales Q4_K / Q6_K de Ollama que piezas_k.py, nucleos mas rapidos.
Cambios contra v1 (medido: v1 ~110 GB/s):
  1. Q4_K: un hilo toma 64 pesos (los dos nibbles de los mismos 32 bytes); en v1 dos hilos leian los mismos bytes.
  2. Cada grupo de hilos hace FILAS filas a la vez: la entrada x se lee una vez y se usa en todas (en v1 se leia por fila).
  3. Q6_K: bytes leidos de 2 en 2 (unsigned short), que es lo que permite el formato de 210 bytes.
La entrada sigue en float32 (no se baja a 8 bits como llama.cpp): misma o mejor precision.
Archivo aparte; no cambia piezas.py, piezas_v2.py ni piezas_k.py.
"""
import numpy as np, cupy as cp
import piezas_k

SRC = r"""
#include <cuda_fp16.h>
#define TPR {TPR}
#define NR {NR}
__device__ __forceinline__ float h2f(const unsigned char* p){ return __half2float(*(const __half*)p); }
__device__ __forceinline__ void esc_k4(const unsigned char* sc, int j, int& s, int& m){
  if (j < 4){ s = sc[j] & 63; m = sc[j + 4] & 63; }
  else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}
extern "C" __global__ void q4k2(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int R, int nsb){
  int g = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  int f0 = g * NR; float a[NR];
  #pragma unroll
  for (int r = 0; r < NR; r++) a[r] = 0.f;
  if (f0 < R){
    size_t fb = (size_t)nsb * 144;
    for (int u = l; u < nsb * 4; u += TPR){
      int sb = u >> 2, p = u & 3;
      const float4* xv = (const float4*)(x + sb * 256 + p * 64);
      float4 xx[16]; float slo = 0.f, shi = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; k++){ xx[k] = xv[k]; float t = xx[k].x + xx[k].y + xx[k].z + xx[k].w; if (k < 8) slo += t; else shi += t; }
      #pragma unroll
      for (int r = 0; r < NR; r++){
        if (f0 + r < R){
          const unsigned char* b = W + (size_t)(f0 + r) * fb + sb * 144;
          int s0, m0, s1, m1; esc_k4(b + 4, 2 * p, s0, m0); esc_k4(b + 4, 2 * p + 1, s1, m1);
          const uint4* q4 = (const uint4*)(b + 16 + p * 32); uint4 v0 = q4[0], v1 = q4[1];
          unsigned w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
          float qlo = 0.f, qhi = 0.f;
          #pragma unroll
          for (int k = 0; k < 8; k++){
            unsigned ww = w[k]; float4 xa = xx[k], xb = xx[k + 8];
            qlo += (float)(ww & 15u) * xa.x + (float)((ww >> 8) & 15u) * xa.y + (float)((ww >> 16) & 15u) * xa.z + (float)((ww >> 24) & 15u) * xa.w;
            qhi += (float)((ww >> 4) & 15u) * xb.x + (float)((ww >> 12) & 15u) * xb.y + (float)((ww >> 20) & 15u) * xb.z + (float)(ww >> 28) * xb.w;
          }
          float d = h2f(b), dm = h2f(b + 2);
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
extern "C" __global__ void q6k2(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int R, int nsb){
  int g = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  int f0 = g * NR; float a[NR];
  #pragma unroll
  for (int r = 0; r < NR; r++) a[r] = 0.f;
  if (f0 < R){
    size_t fb = (size_t)nsb * 210;
    for (int u = l; u < nsb * 4; u += TPR){
      int sb = u >> 2, h = (u >> 1) & 1, gg = u & 1;
      const float* xb = x + sb * 256 + 128 * h + 16 * gg;
      float xr[64];
      #pragma unroll
      for (int t = 0; t < 16; t++){ xr[t] = xb[t]; xr[16 + t] = xb[t + 32]; xr[32 + t] = xb[t + 64]; xr[48 + t] = xb[t + 96]; }
      #pragma unroll
      for (int r = 0; r < NR; r++){
        if (f0 + r < R){
          const unsigned char* b = W + (size_t)(f0 + r) * fb + sb * 210;
          const unsigned short* ql0 = (const unsigned short*)(b + 64 * h + 16 * gg);
          const unsigned short* ql1 = (const unsigned short*)(b + 64 * h + 32 + 16 * gg);
          const unsigned short* qh  = (const unsigned short*)(b + 128 + 32 * h + 16 * gg);
          const signed char* sc = (const signed char*)(b + 192 + 8 * h + gg);
          float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
          #pragma unroll
          for (int t2 = 0; t2 < 8; t2++){
            unsigned A = ql0[t2], B = ql1[t2], Hh = qh[t2];
            #pragma unroll
            for (int e = 0; e < 2; e++){
              int t = 2 * t2 + e; int L0 = (A >> (8 * e)) & 255, L1 = (B >> (8 * e)) & 255, hh = (Hh >> (8 * e)) & 255;
              s1 += (float)(((L0 & 15) | ((hh & 3) << 4)) - 32) * xr[t];
              s2 += (float)(((L1 & 15) | (((hh >> 2) & 3) << 4)) - 32) * xr[16 + t];
              s3 += (float)(((L0 >> 4) | (((hh >> 4) & 3) << 4)) - 32) * xr[32 + t];
              s4 += (float)(((L1 >> 4) | (((hh >> 6) & 3) << 4)) - 32) * xr[48 + t];
            }
          }
          a[r] += h2f(b + 208) * ((float)sc[0] * s1 + (float)sc[2] * s2 + (float)sc[4] * s3 + (float)sc[6] * s4);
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


def _nucleo(tipo, tpr, nr):
    if (tpr, nr) not in _MODS:
        m = cp.RawModule(code=SRC.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[(tpr, nr)] = {'Q4_K': m.get_function('q4k2'), 'Q6_K': m.get_function('q6k2')}
    return _MODS[(tpr, nr)][tipo]


class PiezaK2(piezas_k.PiezaK):
    def __init__(self, nombre, tensores, por_palabra, compara_con=None):
        super().__init__(nombre, tensores, por_palabra)
        self.ejes = EJES
        if compara_con:
            self.compara_con = compara_con

    def medir(self, cfg, rep=100):
        tpr, blk, nr = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['filas']
        k = _nucleo(self.tipo, tpr, nr)
        grupos = (self.R + nr - 1) // nr
        grid = ((grupos * tpr + blk - 1) // blk,)
        def correr(i):
            k(grid, (blk,), (self.copias[i % self.n], self.x, self.y, np.int32(self.R), np.int32(self.nsb)))
        self.y.fill(0); correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y)) / cp.max(cp.abs(self.ref)))
        for i in range(8): correr(i)
        e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
        for i in range(rep): correr(i)
        e1.record(); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        return ms, self.bytes / ms / 1e6, err, err < 1e-4


def crear_seguro(nombre, tensores, por_palabra, compara_con=None):
    try:
        return PiezaK2(nombre, tensores, por_palabra, compara_con)
    except Exception as e:
        return piezas_k.PiezaFallida(nombre, e)
