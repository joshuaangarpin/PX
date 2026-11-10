"""MEJORA atencion_ancha (9 nov 2026, 13:15 Quebec, supervisor Claude).
Es atencion_rapida (fusion_qkv_rope + att1r) con UN cambio: el nucleo de atencion att1w lee 16 bytes por hilo.

Por que: atencion_rapida fue la palabra mas rapida de toda la hora 12:16-13:08 (7,64-7,81 ms; en la MISMA ronda le
gano a qkv_rope r951 7,670 vs 7,752 y a gu_silu r952 7,671 vs 7,762). Su mejor eje fue trozo_att 64 = el MAXIMO que
se probaba, asi que hay que probar trozos mas grandes. Ademas en att1r cada hilo pide solo 8 bytes (uint2) de K y 8
de V por palabra: muchas peticiones chicas. NVIDIA recomienda pedir 16 bytes por hilo (uint4) para cargas limitadas
por la espera de memoria:
https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/
att1w: cada warp se parte en 2 mitades de 16 hilos; cada mitad trabaja una palabra distinta y cada hilo lee 16 bytes
(8 numeros de la cabeza de 128). Al final las dos mitades se juntan con el mismo softmax en linea (shfl_xor 16) y
se escriben pm/pl/po con el MISMO formato que att1r, asi att2 no cambia.
Precision: misma cuenta en float32; solo cambia el orden de las sumas (como los ejes trozo/warps que ya se miden).
Comprobacion honesta (la de atencion_rapida): se BORRAN logits, hh, qh, ao, po y K/V[pos] de las 28 capas antes de
comparar; las 151 936 salidas deben coincidir con la referencia v1 (error < 5e-3) y la palabra debe ser la misma.
Ejes: trozo_att [32, 64, 128], warps_att [4, 8], carga_att [4, 8]. El resto fijo en el mejor de qkv_rope.
compara_con = 'mejora_atencion_rapida' (su mejor: 7,6371 ms en r948).
PRECAUCION: ganancia estimada 0,02-0,08 ms, NO medida; con carga 8 puede usar muchos registros y perder.
No cambia piezas*.py ni ninguna mejora anterior (solo las importa; los cambios son en una copia cargada aparte)."""
import os, sys, gc, time, types, importlib.util
import cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)

NOMBRE = 'mejora_atencion_ancha'
BASE = 'mejora_atencion_rapida'

ATT_W = r"""
#include <cuda_fp16.h>
#define GQ 6
#define D 128
#define NKV 2
#define NW {NW}
#define CH {CH}
#define NH (2 * NW)
#define PW (CH / NH)
#define U {U}
__device__ __forceinline__ void a8(const uint4 x, float* f){
  float2 a = __half22float2(*(const __half2*)&x.x), b = __half22float2(*(const __half2*)&x.y);
  float2 c = __half22float2(*(const __half2*)&x.z), d = __half22float2(*(const __half2*)&x.w);
  f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}
extern "C" __global__ void att1w(const __half* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                                 float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po, int L, int C, float esc){
  int kv = blockIdx.x, trozo = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int h = lane >> 4, ln = lane & 15, hw = 2 * w + h;
  float qv[GQ][8], m[GQ], l[GQ], o[GQ][8];
  #pragma unroll
  for (int g = 0; g < GQ; g++){ m[g] = -1e30f; l[g] = 0.f;
    #pragma unroll
    for (int d = 0; d < 8; d++){ qv[g][d] = __half2float(q[(kv*GQ + g)*D + ln*8 + d]) * esc; o[g][d] = 0.f; } }
  int ini = trozo * CH;
  #pragma unroll 1
  for (int j0 = 0; j0 < PW; j0 += U){
    uint4 kk[U], vv[U];
    #pragma unroll
    for (int u = 0; u < U; u++){
      int p = ini + hw + (j0 + u) * NH;
      if (j0 + u < PW && p < L){
        kk[u] = __ldg((const uint4*)(K + ((size_t)p*NKV + kv)*D + ln*8));
        vv[u] = __ldg((const uint4*)(V + ((size_t)p*NKV + kv)*D + ln*8));
      } else { kk[u] = make_uint4(0u, 0u, 0u, 0u); vv[u] = make_uint4(0u, 0u, 0u, 0u); }
    }
    #pragma unroll
    for (int u = 0; u < U; u++){
      if (j0 + u < PW){                                   // igual para todo el warp
        int p = ini + hw + (j0 + u) * NH;
        bool ok = p < L;                                  // puede ser distinto en cada mitad: los shfl van fuera
        float kf[8], vf[8]; a8(kk[u], kf); a8(vv[u], vf);
        #pragma unroll
        for (int g = 0; g < GQ; g++){
          float s = 0.f;
          #pragma unroll
          for (int d = 0; d < 8; d++) s += qv[g][d]*kf[d];
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);   // solo dentro de la mitad
          if (ok){
            float mn = fmaxf(m[g], s), a = __expf(m[g] - mn), b = __expf(s - mn);
            l[g] = l[g]*a + b;
            #pragma unroll
            for (int d = 0; d < 8; d++) o[g][d] = o[g][d]*a + b*vf[d];
            m[g] = mn; }
        }
      }
    }
  }
  // juntar las dos mitades del warp (mismo softmax en linea)
  #pragma unroll
  for (int g = 0; g < GQ; g++){
    float mo = __shfl_xor_sync(0xffffffff, m[g], 16), lo = __shfl_xor_sync(0xffffffff, l[g], 16);
    float mn = fmaxf(m[g], mo), a = __expf(m[g] - mn), b = __expf(mo - mn);
    #pragma unroll
    for (int d = 0; d < 8; d++){ float oo = __shfl_xor_sync(0xffffffff, o[g][d], 16); o[g][d] = o[g][d]*a + oo*b; }
    l[g] = l[g]*a + lo*b; m[g] = mn; }
  extern __shared__ float sh[];
  float* yo = sh + w*(GQ*2 + GQ*D);
  if (h == 0){
    #pragma unroll
    for (int g = 0; g < GQ; g++){ if (ln == 0){ yo[g] = m[g]; yo[GQ + g] = l[g]; }
      #pragma unroll
      for (int d = 0; d < 8; d++) yo[2*GQ + g*D + ln*8 + d] = o[g][d]; } }
  __syncthreads();
  for (int idx = threadIdx.x; idx < GQ*D; idx += blockDim.x){
    int g = idx / D, d = idx % D; float M = -1e30f;
    for (int ww = 0; ww < NW; ww++) M = fmaxf(M, sh[ww*(GQ*2 + GQ*D) + g]);
    float LL = 0.f, OO = 0.f;
    for (int ww = 0; ww < NW; ww++){ float* s2 = sh + ww*(GQ*2 + GQ*D); float a = __expf(s2[g] - M); LL += s2[GQ + g]*a; OO += s2[2*GQ + g*D + d]*a; }
    size_t base = ((size_t)trozo*NKV*GQ + kv*GQ + g);
    po[base*D + d] = OO; if (d == 0){ pm[base] = M; pl[base] = LL; } }
}
"""
_MODS = {}


def _anota(txt):
    try:
        with open(os.path.join(AQUI, 'resultados', 'ERRORES.txt'), 'a', encoding='utf-8') as fh:
            fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {NOMBRE}: {txt}\n')
    except OSError:
        pass


def _nucleo_ancho(nw, ch, u):
    if ch % (2 * nw) or ch < 2 * nw:
        raise ValueError(f'trozo_att {ch} debe ser multiplo de 2 x warps_att ({2 * nw})')
    if (nw, ch, u) not in _MODS:
        src = ATT_W.replace('{NW}', str(nw)).replace('{CH}', str(ch)).replace('{U}', str(u))
        m = cp.RawModule(code=src, options=('-std=c++14',))
        _MODS[(nw, ch, u)] = m.get_function('att1w')
    return _MODS[(nw, ch, u)]


def crear():
    try:
        spec = importlib.util.spec_from_file_location('base_atencion_rapida_para_ancha',
                                                      os.path.join(AQUI, 'mejoras', 'atencion_rapida.py'))
        ar = importlib.util.module_from_spec(spec); spec.loader.exec_module(ar)
        # copia aparte del modulo: solo aqui se cambia el nucleo, el nombre y la base (el archivo no se toca)
        ar.NOMBRE, ar.BASE = NOMBRE, BASE
        ar._nucleo_att = _nucleo_ancho
        pz = ar.crear()
        if not hasattr(pz, 'capas'):
            raise RuntimeError('no se pudo preparar la base atencion_rapida (ver su linea en ERRORES.txt)')
        pz.nombre, pz.compara_con = NOMBRE, BASE
        pz.ejes = {'grafo': [1], 'hilos_fila_chicas': [16], 'hilos_grupo_chicas': [64], 'filas_chicas': [4],
                   'hilos_fila_bajada_q4': [4], 'filas_gu': [4], 'hilos_fila_gu': [4], 'hilos_grupo_gu': [128],
                   'filas_qkv': [4], 'hilos_fila_qkv': [16], 'hilos_grupo_qkv': [64],
                   'trozo_att': [32, 64, 128], 'warps_att': [4, 8], 'carga_att': [4, 8]}
        _anota('AVISO (no es error): preparada; atencion att1w lee 16 bytes por hilo, 2 palabras por warp')
        return pz
    except Exception as e:
        gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        return _Fallida(e)


class _Fallida:
    def __init__(self, e):
        self.nombre, self.por_palabra, self.bytes, self.compara_con = NOMBRE, 1, 1, BASE
        self.ejes = {'grafo': [1]}
        _anota(f'no se pudo preparar: {e!r}; se anota inf ms, no cuenta')

    def medir(self, cfg, rep=100):
        return float('inf'), 0.0, float('nan'), True
