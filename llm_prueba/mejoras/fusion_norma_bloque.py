"""MEJORA fusion_norma_bloque (9 nov 2026, 11:15 Quebec, supervisor Claude).
Es fusion_qkv_rope (pesos REALES Q4_K/Q6_K, mejor 7,6322 ms en r876) con UN cambio: desaparecen 56 de los 57 nucleos
res_norma por palabra (queda solo el ultimo, antes de la capa final).

Diferencia con fusion_salida_norma (SE RETIRA, ~7,9 ms): aquella hacia la norma en el ULTIMO bloque de la matriz de
salida (contador atomico + __threadfence), y eso la hizo mas lenta. Aqui NO hay contador ni espera entre bloques:
cada bloque de la matriz SIGUIENTE (Q+K+V+RoPE o compuerta+subida+SiLU) calcula el mismo por su cuenta al empezar:
  v = x + y (suma residual) ; inv = rsqrt(media(v*v) + eps) ; xs = v * inv * peso_norma   (en memoria compartida, 6 KB)
y despues usa xs como entrada (igual que antes usaba xn). Es la MISMA formula de res_norma (solo cambia el orden de la
suma de cuadrados dentro del bloque: diferencia de ~1e-7, se comprueba). Cada bloque lee 2 x 1536 numeros que estan en
la cache L2 (12 KB): es barato frente a lanzar un nucleo de 1 solo bloque.
Para que ningun bloque lea x mientras otro lo escribe, la suma residual va en dos memorias que se turnan:
  Q+K+V lee xa + dd (capa anterior) y el bloque 0 escribe xb ; compuerta+subida lee xb + o y el bloque 0 escribe xa.
La V aparte (14 capas) hace lo mismo con xa + dd pero no escribe. El ultimo res_norma (xa + dd, output_norm) se queda.
Comprobacion honesta: antes de comparar se BORRAN xn, xb, hh, qh, K[pos], V[pos] y logits; las 151 936 salidas deben
coincidir con la referencia v1 de matrices separadas (error < 5e-3) y la palabra elegida debe ser la misma.
Ejes: lo ya afinado queda fijo en su mejor; se prueban hilos_grupo_qkv [64, 128] y hilos_grupo_gu [128, 256]
(con grupos mas grandes hay menos bloques repitiendo la norma).
compara_con = 'mejora_fusion_qkv_rope' (7,6322 ms). Objetivo: bajar de 7,62 ms (mejor Ollama) con la misma precision.
PRECAUCION: ganancia estimada ~0,05-0,15 ms (56 nucleos de 1 bloque), NO medida; puede salir peor si la norma repetida
o la memoria compartida frenan las matrices. El bucle decide SE QUEDA o SE RETIRA.
No cambia piezas*.py ni ninguna mejora anterior (solo las importa)."""
import os, sys, gc, time, types, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas_k2

NOMBRE = 'mejora_fusion_norma_bloque'
BASE = 'mejora_fusion_qkv_rope'
MIN_GBS = 60.0
HN = 1536

_X_VIEJO = "const float* __restrict__ x,"
_X_NUEVO = "const float* __restrict__ x_sin_uso,"
_ARGS_VIEJOS = "float* __restrict__ y, int R, int nsb"
_ARGS_NUEVOS = ("float* __restrict__ y, const float* __restrict__ xres, const float* __restrict__ ad,\n"
                "    const float* __restrict__ gw, float* __restrict__ xw, float eps, int sumar, int escribe, int R, int nsb")
_INICIO_VIEJO = "  int g = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;\n"
_INICIO_NUEVO = (
    "  __shared__ __align__(16) float xs_[1536];\n"
    "  __shared__ float red_[32];\n"
    "  {\n"
    "    float s_ = 0.f;\n"
    "    for (int i = threadIdx.x; i < 1536; i += blockDim.x){ float v = xres[i]; if (sumar) v += ad[i]; xs_[i] = v; s_ += v * v; }\n"
    "    for (int o = 16; o > 0; o >>= 1) s_ += __shfl_xor_sync(0xffffffff, s_, o);\n"
    "    if ((threadIdx.x & 31) == 0) red_[threadIdx.x >> 5] = s_;\n"
    "    __syncthreads();\n"
    "    if (threadIdx.x < 32){\n"
    "      float t = threadIdx.x < (blockDim.x >> 5) ? red_[threadIdx.x] : 0.f;\n"
    "      for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);\n"
    "      if (threadIdx.x == 0) red_[0] = t;\n"
    "    }\n"
    "    __syncthreads();\n"
    "    float inv_ = rsqrtf(red_[0] / 1536 + eps);\n"
    "    for (int i = threadIdx.x; i < 1536; i += blockDim.x){\n"
    "      float v = xs_[i];\n"
    "      if (escribe && blockIdx.x == 0) xw[i] = v;\n"
    "      xs_[i] = v * inv_ * gw[i];\n"
    "    }\n"
    "    __syncthreads();\n"
    "  }\n"
    "  const float* x = xs_;\n"
    + _INICIO_VIEJO)
_MODS = {}


def _anota(txt):
    try:
        with open(os.path.join(AQUI, 'resultados', 'ERRORES.txt'), 'a', encoding='utf-8') as fh:
            fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {NOMBRE}: {txt}\n')
    except OSError:
        pass


def _cargar(nombre_mod, archivo):
    spec = importlib.util.spec_from_file_location(nombre_mod, os.path.join(AQUI, 'mejoras', archivo))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _con_norma(src):
    for viejo, n in ((_X_VIEJO, 2), (_ARGS_VIEJOS, 2), (_INICIO_VIEJO, 2)):
        if src.count(viejo) != n:
            raise ValueError(f'no encontre {viejo!r} {n} veces en el codigo de los nucleos')
    return src.replace(_X_VIEJO, _X_NUEVO).replace(_ARGS_VIEJOS, _ARGS_NUEVOS).replace(_INICIO_VIEJO, _INICIO_NUEVO)


def _nucleo(clase, tipo, tpr, nr, fr, fg):
    if nr % 2:
        raise ValueError(f'filas debe ser par (es {nr})')
    k = (clase, tpr, nr)
    if k not in _MODS:
        src = piezas_k2.SRC
        if clase == 'rope':
            src = src.replace(fr._FIN_VIEJO, fr._FIN_NUEVO).replace(fr._FIRMA_VIEJA, fr._FIRMA_NUEVA)
        else:
            src = src.replace(fg._FIN_VIEJO, fg._FIN_NUEVO)
        src = _con_norma(src)
        src = src.replace('void q4k2(', f'void q4k2_{clase}_nb(').replace('void q6k2(', f'void q6k2_{clase}_nb(')
        m = cp.RawModule(code=src.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[k] = {'Q4_K': m.get_function(f'q4k2_{clase}_nb'), 'Q6_K': m.get_function(f'q6k2_{clase}_nb')}
    return _MODS[k][tipo]


def _plan(self, B, gemv, cfg_gu, cfg_qkv):
    K = B._mod(); ops = []
    H, NQ, NKV, D, L, GQ, POS = B.H, B.NQ, B.NKV, B.D, B.L, B.GQ, B.POS
    xa, xb, xn, eps = self.x, self.xb, self.xn, self.eps
    tg, bg, ng = cfg_gu
    tq, bq_, nq = cfg_qkv
    fr, fg = self._fr, self._fg

    def gemv_gu(m, c):
        kn = _nucleo('silu', m.tipo, tg, ng, fr, fg)
        grid = ((((m.R + ng - 1) // ng) * tg + bg - 1) // bg,)
        args = (m.W, xn, self.hh, xb, self.o, c['fn'], xa, eps, np.int32(1), np.int32(1), np.int32(m.R), np.int32(m.nsb))
        return lambda: kn(grid, (bg,), args)

    def gemv_rope(m, off, c, l, escribe):
        kn = _nucleo('rope', m.tipo, tq, nq, fr, fg)
        grid = ((((m.R + nq - 1) // nq) * tq + bq_ - 1) // bq_,)
        args = (m.W, xn, self.qkv, xa, self.dd, c['an'], xb, eps, np.int32(1 if l else 0), np.int32(escribe),
                np.int32(m.R), np.int32(m.nsb), np.int32(off), c['bqkv'],
                self.cs, self.sn, self.qh, c['K'], c['V'], np.int32(POS))
        return lambda: kn(grid, (bq_,), args)

    ops.append(lambda: K['copiar'](((H + 255) // 256,), (256,), (self.x0, xa, np.int32(H))))
    esc, shm = np.float32(1 / np.sqrt(D)), self.nwp * (GQ * 2 + GQ * D) * 4
    for l, c in enumerate(self.capas):
        ops.append(gemv_rope(c['qkv'], 0, c, l, 1))                 # norma(xa+dd) + Q+K(+V) + sesgo + RoPE ; xb = xa+dd
        if c['v_aparte'] is not None:
            ops.append(gemv_rope(c['v_aparte'], fr.NQK, c, l, 0))    # misma norma, V aparte, no escribe
        ops.append(lambda c=c: K['att1']((NKV, self.nt), (32 * self.nwp,),
                   (self.qh, c['K'], c['V'], self.pm, self.pl, self.po, np.int32(L), np.int32(self.trozo), esc), shared_mem=shm))
        ops.append(lambda: K['att2']((NQ,), (D,), (self.pm, self.pl, self.po, self.ao, np.int32(self.nt))))
        ops.append(gemv(c['o'], self.ao, self.o))
        ops.append(gemv_gu(c['gu'], c))                             # norma(xb+o) + compuerta+subida+SiLU ; xa = xb+o
        ops.append(gemv(c['dn'], self.hh, self.dd))
    ops.append(lambda: K['res_norma']((1,), (256,), (xa, self.dd, self.onorm, xn, np.int32(H), eps, np.int32(1))))
    ops.append(gemv(self.out, xn, self.logits))
    return ops


def _medir(self, cfg, rep=100):
    try:
        cp.cuda.Device().synchronize()
        clave = ('nb', int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']), int(cfg['filas_chicas']),
                 int(cfg['hilos_fila_bajada_q4']), int(cfg['hilos_fila_gu']), int(cfg['hilos_grupo_gu']), int(cfg['filas_gu']),
                 int(cfg['hilos_fila_qkv']), int(cfg['hilos_grupo_qkv']), int(cfg['filas_qkv']))
        if clave not in self.planes:
            self.planes[clave] = _plan(self, self._B, self._gemv_v3(*clave[1:5]), clave[5:8], clave[8:11])
        plan = self.planes[clave]

        def palabra():
            for op in plan:
                op()
        with self.s:
            if clave not in self.grafos:
                palabra(); self.s.synchronize()
                self.s.begin_capture(); palabra(); self.grafos[clave] = self.s.end_capture()
            gr = self.grafos[clave]
            hacer = lambda: gr.launch(self.s)
            # borrar todo lo que estos nucleos deben escribir: asi no puede "acertar" con valores viejos
            self.logits.fill(0); self.hh.fill(0); self.qh.fill(0); self.xn.fill(0); self.xb.fill(0)
            for c in self.capas:
                c['K'][self._B.POS].fill(0); c['V'][self._B.POS].fill(0)
            hacer(); self.s.synchronize()
            err = float(cp.max(cp.abs(self.logits - self.ref)) / (cp.max(cp.abs(self.ref)) + 1e-12))
            igual = int(cp.argmax(self.logits)) == self.top
            for _ in range(3):
                hacer()
            e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record(self.s)
            for _ in range(rep):
                hacer()
            e1.record(self.s); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        if not (err < 5e-3 and igual):
            _anota(f'{cfg}: NO coincide con la cadena v1 (error {err:.2e}, misma palabra: {igual}); inf ms, no cuenta')
            return float('inf'), 0.0, err, True
        gbs = self.bytes / ms / 1e6
        if gbs < MIN_GBS:
            libre, total = cp.cuda.runtime.memGetInfo()
            _anota(f'{cfg}: tarjeta lenta ({ms:.1f} ms = {gbs:.0f} GB/s, libre {libre / 2**20:.0f} MB); inf ms, no cuenta')
            return float('inf'), 0.0, err, True
        return ms, gbs, err, True
    except Exception as e:
        _anota(f'{cfg}: fallo al medir: {e!r}; inf ms, no cuenta')
        return float('inf'), 0.0, float('nan'), True


def crear():
    try:
        fr = _cargar('base_fusion_qkv_rope_para_nb', 'fusion_qkv_rope.py')
        pz = fr.crear()                                  # carga pesos, referencia v1, pega e intercala Q/K y g/u
        if not hasattr(pz, 'capas'):
            raise RuntimeError('no se pudo preparar la base fusion_qkv_rope (ver su linea en ERRORES.txt)')
        if int(pz._B.H) != HN or pz.x.size != HN:
            raise ValueError(f'tamano de x inesperado ({pz.x.size}, esperado {HN})')
        for c in pz.capas:
            if not c.get('gu_silu'):
                raise ValueError('hay capas sin compuerta+subida+SiLU juntas; esta mejora necesita las 28')
            for m in [c['qkv'], c['gu']] + ([c['v_aparte']] if c['v_aparte'] is not None else []):
                if m.nsb * 256 != HN:
                    raise ValueError(f'{m.nombre}: entrada de {m.nsb * 256}, esperado {HN}')
        pz.xb = cp.zeros_like(pz.x)
        pz._fr = fr
        pz.planes, pz.grafos = {}, {}
        pz.nombre, pz.compara_con = NOMBRE, BASE
        pz.ejes = {'grafo': [1], 'hilos_fila_chicas': [16], 'hilos_grupo_chicas': [64], 'filas_chicas': [4],
                   'hilos_fila_bajada_q4': [4], 'filas_gu': [4], 'hilos_fila_gu': [4], 'hilos_grupo_gu': [128, 256],
                   'filas_qkv': [4], 'hilos_fila_qkv': [16], 'hilos_grupo_qkv': [64, 128]}
        pz.medir = types.MethodType(_medir, pz)
        _anota('AVISO (no es error): preparada; cada bloque de Q+K+V y de compuerta+subida hace su propia norma '
               '(56 res_norma menos por palabra, sin contador)')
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
