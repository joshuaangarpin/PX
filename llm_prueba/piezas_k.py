"""PIEZAS K: nucleos PX que leen los pesos REALES de Ollama tal como vienen en el archivo GGUF
(Q4_K y Q6_K, los mismos bytes que lee Ollama), sin convertirlos a otro formato (no se pierde precision).

Archivo aparte: no cambia piezas.py ni piezas_v2.py. Lo usan las mejoras de la carpeta mejoras/
(real_q4k_compuerta, real_q6k_bajada, real_q6k_palabras), que el bucle de noche mide solo.
Cada pieza se comprueba contra la cuenta en float64 del procesador con los mismos pesos.
Medicion honesta: 8 capas distintas (mas de 24 MB de cache L2) o la capa de palabras entera (191 MB).
"""
import json, os, sys
import numpy as np, cupy as cp

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, 'pesos_reales'))
from gguf_mini import GGUF, BLOQUE, deq_q4_k, deq_q6_k   # noqa: E402

SRC = r"""
#include <cuda_fp16.h>
#define TPR {TPR}
__device__ __forceinline__ float h2f(const unsigned char* p){ return __half2float(*(const __half*)p); }

// Q4_K: superbloque de 256 pesos = 144 bytes (d, dmin, 12 bytes de escalas/minimos de 6 bits, 128 bytes de nibbles).
// Cada hilo toma un sub-bloque de 32 pesos: w = d*sc*q - dmin*m.
extern "C" __global__ void gemv_q4k(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                    float* __restrict__ y, int R, int nsb){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  bool valida = fila < R; float a = 0.f;
  if (valida){
    const unsigned char* fw = W + (size_t)fila * nsb * 144;
    for (int j = l; j < nsb * 8; j += TPR){
      const unsigned char* b = fw + (j >> 3) * 144; int js = j & 7;
      const unsigned char* sc = b + 4; int s, m;
      if (js < 4){ s = sc[js] & 63; m = sc[js + 4] & 63; }
      else { s = (sc[js + 4] & 0xF) | ((sc[js - 4] >> 6) << 4); m = (sc[js + 4] >> 4) | ((sc[js] >> 6) << 4); }
      const uint4* q4 = (const uint4*)(b + 16 + (js >> 1) * 32);
      uint4 v0 = q4[0], v1 = q4[1];
      unsigned w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      int sh = (js & 1) ? 4 : 0;
      const float4* xv = (const float4*)(x + (j >> 3) * 256 + js * 32);
      float sq = 0.f, sx = 0.f;
      #pragma unroll
      for (int k = 0; k < 8; k++){
        float4 xx = xv[k]; unsigned ww = w[k] >> sh;
        sq += (float)(ww & 15u) * xx.x + (float)((ww >> 8) & 15u) * xx.y
            + (float)((ww >> 16) & 15u) * xx.z + (float)((ww >> 24) & 15u) * xx.w;
        sx += xx.x + xx.y + xx.z + xx.w;
      }
      a += h2f(b) * (float)s * sq - h2f(b + 2) * (float)m * sx;
    }
  }
  #pragma unroll
  for (int o = TPR / 2; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o, TPR);
  if (valida && l == 0) y[fila] = a;
}

// Q6_K: superbloque de 256 pesos = 210 bytes (128 ql, 64 qh, 16 escalas int8, d).
// Cada hilo toma una unidad de 64 pesos (mitad h, grupo g) con 4 escalas.
extern "C" __global__ void gemv_q6k(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                    float* __restrict__ y, int R, int nsb){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  bool valida = fila < R; float a = 0.f;
  if (valida){
    const unsigned char* fw = W + (size_t)fila * nsb * 210;
    for (int j = l; j < nsb * 4; j += TPR){
      const unsigned char* b = fw + (j >> 2) * 210; int h = (j >> 1) & 1, g = j & 1;
      const unsigned char* ql = b + 64 * h + 16 * g;
      const unsigned char* qh = b + 128 + 32 * h + 16 * g;
      const signed char* sc = (const signed char*)(b + 192 + 8 * h + g);
      const float* xb = x + (j >> 2) * 256 + 128 * h + 16 * g;
      float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
      #pragma unroll
      for (int t = 0; t < 16; t++){
        int L0 = ql[t], L1 = ql[t + 32], Hh = qh[t];
        s1 += (float)(((L0 & 15) | ((Hh & 3) << 4)) - 32) * xb[t];
        s2 += (float)(((L1 & 15) | (((Hh >> 2) & 3) << 4)) - 32) * xb[t + 32];
        s3 += (float)(((L0 >> 4) | (((Hh >> 4) & 3) << 4)) - 32) * xb[t + 64];
        s4 += (float)(((L1 >> 4) | (((Hh >> 6) & 3) << 4)) - 32) * xb[t + 96];
      }
      a += h2f(b + 208) * ((float)sc[0] * s1 + (float)sc[2] * s2 + (float)sc[4] * s3 + (float)sc[6] * s4);
    }
  }
  #pragma unroll
  for (int o = TPR / 2; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o, TPR);
  if (valida && l == 0) y[fila] = a;
}
"""
EJES = {'hilos_fila': [2, 4, 8, 16, 32], 'hilos_grupo': [64, 128, 256, 512]}
_MODS = {}


def _nucleo(tipo, tpr):
    if tpr not in _MODS:
        m = cp.RawModule(code=SRC.replace('{TPR}', str(tpr)), options=('-std=c++14',))
        _MODS[tpr] = {'Q4_K': m.get_function('gemv_q4k'), 'Q6_K': m.get_function('gemv_q6k')}
    return _MODS[tpr][tipo]


def ruta_modelo():
    base = os.environ.get('OLLAMA_MODELS', os.path.join(os.path.expanduser('~'), '.ollama', 'models'))
    man = os.path.join(base, 'manifests', 'registry.ollama.ai', 'library', 'qwen2.5', '1.5b')
    capas = json.load(open(man, encoding='utf-8'))['layers']
    dig = [c['digest'] for c in capas if c['mediaType'].endswith('.model')][0]
    return os.path.join(base, 'blobs', dig.replace(':', '-'))


_GGUF = None
def gguf():
    global _GGUF
    if _GGUF is None:
        _GGUF = GGUF(ruta_modelo())
    return _GGUF


class PiezaK:
    """GEMV con pesos reales del archivo de Ollama. tensores: lista de nombres (una copia por tensor)."""
    def __init__(self, nombre, tensores, por_palabra):
        g = gguf()
        self.nombre, self.por_palabra, self.ejes = nombre, por_palabra, EJES
        self.tipo, forma, _ = g.tensores[tensores[0]]
        self.C, self.R = forma[0], forma[1]
        self.nsb = self.C // 256
        self.copias = []
        for t in tensores:
            tipo, forma, crudo = g.crudo(t)
            if tipo != self.tipo or forma != [self.C, self.R]:
                raise ValueError(f'{t}: tipo o forma distinta ({tipo} {forma})')
            self.copias.append(cp.asarray(np.ascontiguousarray(crudo)))
        self.n = len(self.copias)
        rng = np.random.default_rng(7)
        xn = rng.standard_normal(self.C).astype(np.float32)
        self.x = cp.asarray(xn)
        # cuenta de comprobacion en float64, por trozos de filas (la capa de palabras no cabe entera)
        _, _, crudo = g.crudo(tensores[0])
        pb, bb = BLOQUE[self.tipo]
        fb = self.C // pb * bb
        deq = deq_q4_k if self.tipo == 'Q4_K' else deq_q6_k
        ref = []
        for r0 in range(0, self.R, 8192):
            r1 = min(self.R, r0 + 8192)
            Wd = deq(np.asarray(crudo[r0 * fb:r1 * fb])).reshape(r1 - r0, self.C).astype(np.float64)
            ref.append(Wd @ xn.astype(np.float64))
        self.ref = cp.asarray(np.concatenate(ref).astype(np.float32))
        self.bytes = self.copias[0].nbytes
        self.y = cp.empty(self.R, cp.float32)

    def medir(self, cfg, rep=100):
        tpr, blk = cfg['hilos_fila'], cfg['hilos_grupo']
        k = _nucleo(self.tipo, tpr)
        grid = ((self.R * tpr + blk - 1) // blk,)
        def correr(i):
            k(grid, (blk,), (self.copias[i % self.n], self.x, self.y, np.int32(self.R), np.int32(self.nsb)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(self.ref - self.y)) / cp.max(cp.abs(self.ref)))
        for i in range(8): correr(i)
        e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
        for i in range(rep): correr(i)
        e1.record(); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        return ms, self.bytes / ms / 1e6, err, err < 1e-4


class PiezaFallida:
    """Si una pieza no se puede preparar, el bucle no se cae: la pieza sale 'incorrecta' y el motivo queda en ERRORES.txt."""
    def __init__(self, nombre, error):
        self.nombre, self.por_palabra, self.bytes, self.ejes = nombre, 1, 1, {'hilos_fila': [8], 'hilos_grupo': [128]}
        try:
            with open(os.path.join(AQUI, 'resultados', 'ERRORES.txt'), 'a', encoding='utf-8') as f:
                f.write(f'mejora {nombre} no se pudo preparar: {error!r}\n')
        except OSError:
            pass

    def medir(self, cfg, rep=100):
        return float('nan'), 0.0, float('nan'), False


def crear_seguro(nombre, tensores, por_palabra):
    try:
        return PiezaK(nombre, tensores, por_palabra)
    except Exception as e:
        return PiezaFallida(nombre, e)
