"""MEJORA palabra_real2 (9 nov 2026, 04:20 Quebec, supervisor Claude).
Es palabra_real con UN arreglo: la referencia v1 salia mal por una CARRERA.
Hallazgo (resultados/ERRORES.txt, 03:20-04:08): la misma pieza paso en las rondas 689-691 y despues fallo SIEMPRE,
con un error distinto en cada carga (1.12, 1.20, 1.28, 1.34, 1.50, 1.68e13) y a veces 'referencia v1 no finita'.
Causa: los pesos, x0, cos/sin y los ceros se suben a la tarjeta en la cola por defecto; la cola propia era
'non_blocking' (no espera a la cola por defecto) y la subida desde memoria normal puede seguir en curso cuando la
funcion ya volvio. La cadena de referencia empezaba a leer datos a medio subir -> referencia distinta en cada carga.
Arreglo: esperar a TODA la tarjeta (Device().synchronize()) antes de la referencia y al empezar cada medicion,
y calcular la referencia DOS veces: si no salen identicas, no se mide (se anota el motivo).
Todo lo demas igual que palabra_real (pesos REALES Q4_K/Q6_K del GGUF, misma cadena, mismos ejes).
Cadena por capa (28 capas):  norma -> Q,K,V reales + sesgo -> RoPE (tipo NEOX de Qwen2) -> escribir K,V en la memoria
(posicion 1023) -> atencion con 1 024 palabras -> salida real -> residual + norma -> compuerta y subida reales ->
SiLU*subida -> bajada real (Q6_K o Q4_K segun la capa) ; al final: residual + norma final + capa de palabras real (Q6_K).
Nucleos: piezas_k2 (los v2 medidos a 163-182 GB/s) con las mejores configuraciones de resultados/memoria.json.
Comprobacion: la MISMA cadena hecha con los nucleos v1 de piezas_k (codigo distinto, ya comprobado contra float64);
las 151 936 salidas deben coincidir (error relativo < 5e-3) y la palabra elegida (argmax) debe ser la misma.
Ejes: grafo (0 = nucleo por nucleo, 1 = toda la palabra en un grafo CUDA) y hilos_fila de las matrices chicas (Q,K,V,salida).
PRECAUCION: norma, RoPE y SiLU son las mismas en la cadena v1 y v2 (no se comprueban contra referencia_qwen.py aqui);
el texto de entrada es una ficha fija (no una conversacion real) y no incluye el argmax ni la lectura de la ficha.
Si algo falla, la mejora se anota con 'inf' ms (no cuenta) y el motivo queda en resultados/ERRORES.txt,
para que el bucle no se quede atascado repitiendola.
No cambia piezas.py, piezas_v2.py, piezas_k.py ni piezas_k2.py."""
import os, sys, json, time
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas as P, piezas_k, piezas_k2

NOMBRE = 'mejora_palabra_real2'
H, NQ, NKV, D, L, GQ = 1536, 12, 2, 128, 1024, 6
POS, FICHA = L - 1, 9707

SRC = r"""
#include <cuda_fp16.h>
extern "C" __global__ void copiar(const float* __restrict__ a, float* __restrict__ b, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = a[i];
}
// si sumar: x += a ; despues xn = x / rms(x) * g. Un solo bloque de 256 hilos.
extern "C" __global__ void res_norma(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ g,
                                     float* __restrict__ xn, int n, float eps, int sumar){
  __shared__ float red[32];
  float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x){ float v = x[i]; if (sumar){ v += a[i]; x[i] = v; } s += v * v; }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32){
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) xn[i] = x[i] * inv * g[i];
}
// q (12x128), k (2x128), v (2x128) recien salidos: suma sesgo, gira Q y K (NEOX: mitades i e i+64),
// q -> qh (half) ; k, v -> memoria K, V (half) en la posicion pos.
extern "C" __global__ void sesgo_rope(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ bq, const float* __restrict__ bk, const float* __restrict__ bv,
    const float* __restrict__ cs, const float* __restrict__ sn,
    __half* __restrict__ qh, __half* __restrict__ K, __half* __restrict__ V, int pos){
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 14 * 64){
    int h = t / 64, i = t % 64; float c = cs[i], s = sn[i];
    if (h < 12){
      int j = h * 128 + i; float a = q[j] + bq[j], b = q[j + 64] + bq[j + 64];
      qh[j] = __float2half(a * c - b * s); qh[j + 64] = __float2half(b * c + a * s);
    } else {
      int kh = h - 12, j = kh * 128 + i; float a = k[j] + bk[j], b = k[j + 64] + bk[j + 64];
      size_t o = ((size_t)pos * 2 + kh) * 128 + i;
      K[o] = __float2half(a * c - b * s); K[o + 64] = __float2half(b * c + a * s);
    }
  } else if (t < 14 * 64 + 256){
    int j = t - 14 * 64; V[(size_t)pos * 256 + j] = __float2half(v[j] + bv[j]);
  }
}
extern "C" __global__ void silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n){ float a = g[i]; h[i] = a / (1.f + expf(-a)) * u[i]; }
}
"""
_MOD = {}


def _mod():
    if not _MOD:
        m = cp.RawModule(code=SRC, options=('-std=c++14',))
        for n in ('copiar', 'res_norma', 'sesgo_rope', 'silu_mul'):
            _MOD[n] = m.get_function(n)
        a = cp.RawModule(code=P.ATT_SRC, options=('-std=c++14',))
        _MOD['att1'], _MOD['att2'] = a.get_function('att1'), a.get_function('att2')
    return _MOD


def _anota_error(txt):
    try:
        with open(os.path.join(AQUI, 'resultados', 'ERRORES.txt'), 'a', encoding='utf-8') as fh:
            fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {NOMBRE}: {txt}\n')
    except OSError:
        pass


def _memoria():
    try:
        with open(os.path.join(AQUI, 'resultados', 'memoria.json')) as fh:
            return json.load(fh).get('piezas', {})
    except Exception:
        return {}


def _cfg(mem, nombre, defecto):
    try:
        c = mem[nombre]['mejor']
        return {k: int(c[k]) for k in defecto}
    except Exception:
        return dict(defecto)


class Mat:
    """una matriz real del GGUF, con sus bytes tal cual (Q4_K o Q6_K)."""
    def __init__(self, g, nombre):
        tipo, forma, crudo = g.crudo(nombre)
        if tipo not in ('Q4_K', 'Q6_K'):
            raise ValueError(f'{nombre}: tipo {tipo} no soportado por esta mejora (solo Q4_K y Q6_K)')
        self.nombre, self.tipo, self.C, self.R = nombre, tipo, int(forma[0]), int(forma[1])
        if self.C % 256:
            raise ValueError(f'{nombre}: {self.C} columnas no es multiplo de 256')
        self.nsb = self.C // 256
        self.W = cp.asarray(np.ascontiguousarray(crudo))
        self.bytes = self.W.nbytes


def _vec(g, nombre, n):
    if nombre not in g.tensores:
        return cp.zeros(n, cp.float32)
    v = np.ascontiguousarray(g.tensor(nombre).reshape(-1).astype(np.float32))
    if v.size != n:
        raise ValueError(f'{nombre}: tamano {v.size}, esperaba {n}')
    return cp.asarray(v)


class PalabraReal:
    def __init__(self):
        g = piezas_k.gguf()
        mem = _memoria()
        self.nombre, self.por_palabra, self.compara_con = NOMBRE, 1, 'palabra'
        self.ejes = {'grafo': [0, 1], 'hilos_fila_chicas': [8, 16, 32]}
        self.cfg_q4_grande = _cfg(mem, 'mejora_real2_q4k_compuerta', {'hilos_fila': 4, 'hilos_grupo': 256, 'filas': 4})
        self.cfg_q6_bajada = _cfg(mem, 'mejora_real2_q6k_bajada', {'hilos_fila': 8, 'hilos_grupo': 64, 'filas': 1})
        self.cfg_q6_grande = _cfg(mem, 'mejora_real2_q6k_palabras', {'hilos_fila': 8, 'hilos_grupo': 64, 'filas': 4})
        ca = _cfg(mem, 'atencion1024', {'warps_bloque': 4, 'trozo': 32})
        self.nwp, self.trozo = ca['warps_bloque'], ca['trozo']
        self.nt = (L + self.trozo - 1) // self.trozo
        eps = float(g.meta.get('qwen2.attention.layer_norm_rms_epsilon', 1e-6))
        self.eps = np.float32(eps)
        theta = float(g.meta.get('qwen2.rope.freq_base', 1e6))
        inv = theta ** (-np.arange(0, D, 2, dtype=np.float64) / D)
        ang = POS * inv
        self.cs, self.sn = cp.asarray(np.cos(ang).astype(np.float32)), cp.asarray(np.sin(ang).astype(np.float32))
        # capas
        rs = cp.random.RandomState(11)
        self.capas = []
        for l in range(28):
            b = f'blk.{l}.'
            c = {n: Mat(g, b + t) for n, t in (('q', 'attn_q.weight'), ('k', 'attn_k.weight'), ('v', 'attn_v.weight'),
                                                ('o', 'attn_output.weight'), ('gt', 'ffn_gate.weight'),
                                                ('up', 'ffn_up.weight'), ('dn', 'ffn_down.weight'))}
            c['bq'], c['bk'], c['bv'] = _vec(g, b + 'attn_q.bias', NQ * D), _vec(g, b + 'attn_k.bias', NKV * D), _vec(g, b + 'attn_v.bias', NKV * D)
            c['an'], c['fn'] = _vec(g, b + 'attn_norm.weight', H), _vec(g, b + 'ffn_norm.weight', H)
            c['K'] = rs.standard_normal((L, NKV, D), dtype=cp.float32).astype(cp.float16)
            c['V'] = rs.standard_normal((L, NKV, D), dtype=cp.float32).astype(cp.float16)
            self.capas.append(c)
        self.onorm = _vec(g, 'output_norm.weight', H)
        self.out = Mat(g, 'output.weight' if 'output.weight' in g.tensores else 'token_embd.weight')
        self.I = self.capas[0]['gt'].R
        # entrada: la fila de una ficha fija de la tabla de fichas (descuantizada en el procesador)
        tipo, forma, crudo = g.crudo('token_embd.weight')
        pb, bb = piezas_k.BLOQUE[tipo]; fb = int(forma[0]) // pb * bb
        fila = np.asarray(crudo[FICHA * fb:(FICHA + 1) * fb])
        deq = {'Q4_K': piezas_k.deq_q4_k, 'Q6_K': piezas_k.deq_q6_k}.get(tipo)
        x0 = deq(fila) if deq else g.tensor('token_embd.weight')[FICHA]
        self.x0 = cp.asarray(np.ascontiguousarray(x0[:H], dtype=np.float32))
        # memoria de trabajo (todo reservado antes: nada se reserva dentro del grafo)
        f32 = lambda n: cp.zeros(n, cp.float32)
        self.x, self.xn, self.q, self.k, self.v = f32(H), f32(H), f32(NQ * D), f32(NKV * D), f32(NKV * D)
        self.ao, self.o, self.dd = f32(NQ * D), f32(H), f32(H)
        self.gt, self.up, self.hh = f32(self.I), f32(self.I), f32(self.I)
        self.logits = f32(self.out.R)
        self.qh = cp.zeros(NQ * D, cp.float16)
        self.pm, self.pl, self.po = f32(self.nt * NQ), f32(self.nt * NQ), f32(self.nt * NQ * D)
        self.bytes = sum(m.bytes for c in self.capas for m in c.values() if isinstance(m, Mat)) + self.out.bytes \
            + 28 * 2 * L * NKV * D * 2
        cp.cuda.Device().synchronize()                       # ARREGLO: todo subido antes de empezar
        self.s = cp.cuda.Stream(non_blocking=True)
        self.planes, self.grafos = {}, {}
        # referencia: misma cadena con los nucleos v1 (piezas_k), sin grafo, hecha DOS veces
        plan_v1 = self._plan(self._gemv_v1)
        refs = []
        for _ in range(2):
            with self.s:
                self.logits.fill(0)
                for op in plan_v1:
                    op()
                refs.append(self.logits.copy())
                self.s.synchronize()
        cp.cuda.Device().synchronize()
        self.ref = refs[0]
        if not bool(cp.all(refs[0] == refs[1])):
            raise ValueError('la referencia v1 no es repetible (dos veces la misma cadena dio distinto)')
        if not bool(cp.all(cp.isfinite(self.ref))):
            raise ValueError('la referencia v1 dio valores no finitos')
        self.top = int(cp.argmax(self.ref))

    # --- lanzadores de matrices ---
    def _gemv_v1(self, m, x, y):
        k = piezas_k._nucleo(m.tipo, 8)
        grid, blk, args = ((m.R * 8 + 127) // 128,), (128,), (m.W, x, y, np.int32(m.R), np.int32(m.nsb))
        return lambda: k(grid, blk, args)

    def _gemv_v2_con(self, tpr_chicas):
        def gemv(m, x, y):
            if m.R >= 8000:
                cfg = self.cfg_q4_grande if m.tipo == 'Q4_K' else self.cfg_q6_grande
            elif m.tipo == 'Q6_K' and m.C > H:
                cfg = self.cfg_q6_bajada
            else:
                cfg = {'hilos_fila': tpr_chicas, 'hilos_grupo': 128, 'filas': 1}
            tpr, blk, nr = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['filas']
            k = piezas_k2._nucleo(m.tipo, tpr, nr)
            grupos = (m.R + nr - 1) // nr
            grid, args = ((grupos * tpr + blk - 1) // blk,), (m.W, x, y, np.int32(m.R), np.int32(m.nsb))
            return lambda: k(grid, (blk,), args)
        return gemv

    # --- la palabra como lista de lanzamientos ---
    def _plan(self, gemv):
        K = _mod(); ops = []
        x, xn = self.x, self.xn
        ops.append(lambda: K['copiar'](((H + 255) // 256,), (256,), (self.x0, x, np.int32(H))))
        esc, shm = np.float32(1 / np.sqrt(D)), self.nwp * (GQ * 2 + GQ * D) * 4
        for l, c in enumerate(self.capas):
            ops.append(lambda c=c, l=l: K['res_norma']((1,), (256,), (x, self.dd, c['an'], xn, np.int32(H), self.eps, np.int32(1 if l else 0))))
            ops += [gemv(c['q'], xn, self.q), gemv(c['k'], xn, self.k), gemv(c['v'], xn, self.v)]
            ops.append(lambda c=c: K['sesgo_rope'](((14 * 64 + 256 + 255) // 256,), (256,),
                       (self.q, self.k, self.v, c['bq'], c['bk'], c['bv'], self.cs, self.sn, self.qh, c['K'], c['V'], np.int32(POS))))
            ops.append(lambda c=c: K['att1']((NKV, self.nt), (32 * self.nwp,),
                       (self.qh, c['K'], c['V'], self.pm, self.pl, self.po, np.int32(L), np.int32(self.trozo), esc), shared_mem=shm))
            ops.append(lambda: K['att2']((NQ,), (D,), (self.pm, self.pl, self.po, self.ao, np.int32(self.nt))))
            ops.append(gemv(c['o'], self.ao, self.o))
            ops.append(lambda c=c: K['res_norma']((1,), (256,), (x, self.o, c['fn'], xn, np.int32(H), self.eps, np.int32(1))))
            ops += [gemv(c['gt'], xn, self.gt), gemv(c['up'], xn, self.up)]
            ops.append(lambda: K['silu_mul'](((self.I + 255) // 256,), (256,), (self.gt, self.up, self.hh, np.int32(self.I))))
            ops.append(gemv(c['dn'], self.hh, self.dd))
        ops.append(lambda: K['res_norma']((1,), (256,), (x, self.dd, self.onorm, xn, np.int32(H), self.eps, np.int32(1))))
        ops.append(gemv(self.out, xn, self.logits))
        return ops

    def medir(self, cfg, rep=100):
        try:
            cp.cuda.Device().synchronize()                   # ARREGLO: nada pendiente en otra cola
            tpr = int(cfg['hilos_fila_chicas'])
            if tpr not in self.planes:
                self.planes[tpr] = self._plan(self._gemv_v2_con(tpr))
            plan = self.planes[tpr]
            def palabra():
                for op in plan:
                    op()
            with self.s:
                if cfg['grafo']:
                    if tpr not in self.grafos:
                        palabra(); self.s.synchronize()          # compila y calienta fuera de la grabacion
                        self.s.begin_capture(); palabra(); self.grafos[tpr] = self.s.end_capture()
                    gr = self.grafos[tpr]
                    hacer = lambda: gr.launch(self.s)
                else:
                    hacer = palabra
                self.logits.fill(0); hacer(); self.s.synchronize()
                err = float(cp.max(cp.abs(self.logits - self.ref)) / (cp.max(cp.abs(self.ref)) + 1e-12))
                igual = int(cp.argmax(self.logits)) == self.top
                for _ in range(3):
                    hacer()
                e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record(self.s)
                for _ in range(rep):
                    hacer()
                e1.record(self.s); e1.synchronize()
            ms = cp.cuda.get_elapsed_time(e0, e1) / rep
            ok = bool(err < 5e-3 and igual)
            if not ok:
                _anota_error(f'{cfg}: NO coincide con la cadena v1 (error {err:.2e}, misma palabra: {igual}); se anota inf ms, no cuenta')
                return float('inf'), 0.0, err, True
            return ms, self.bytes / ms / 1e6, err, True
        except Exception as e:
            _anota_error(f'{cfg}: fallo al medir: {e!r}; se anota inf ms, no cuenta')
            return float('inf'), 0.0, float('nan'), True


class _Fallida:
    def __init__(self, e):
        self.nombre, self.por_palabra, self.bytes, self.compara_con = NOMBRE, 1, 1, 'palabra'
        self.ejes = {'grafo': [1]}
        _anota_error(f'no se pudo preparar: {e!r}; se anota inf ms, no cuenta')

    def medir(self, cfg, rep=100):
        return float('inf'), 0.0, float('nan'), True


def crear():
    try:
        return PalabraReal()
    except Exception as e:
        cp.get_default_memory_pool().free_all_blocks()
        return _Fallida(e)
