"""MEJORA fusion_gu_silu (9 nov 2026, 07:20 Quebec, supervisor Claude).
Es fusion_qkv_compuerta (pesos REALES Q4_K/Q6_K, 7,80 ms en r831) con UN cambio: desaparece el nucleo SiLU*subida
(28 nucleos por palabra), porque la cuenta se hace al final del nucleo compuerta+subida.

Como: en la matriz pegada compuerta+subida (17 920 filas) las filas se INTERCALAN: fila 2i = compuerta i,
fila 2i+1 = subida i (mismos bytes, solo otro orden). Con 'filas' par (2 o 4), el MISMO grupo de hilos calcula
compuerta_i y subida_i y escribe directo h_i = g / (1 + expf(-g)) * u (la misma formula exacta del nucleo silu_mul
de palabra_real2). Ningun calculo extra, ninguna lectura extra: cada fila se suma igual que antes (mismo orden),
solo cambia donde se guarda. Es la misma idea que llama.cpp ya usa (GEMV + GLU fusionados, PR #16715).
Comprobacion: la referencia v1 se calcula con las matrices ORIGINALES separadas (heredado de palabra_real2/fusion,
dos veces, debe ser repetible); las 151 936 salidas deben coincidir (error < 5e-3) y la palabra elegida debe ser
la misma. Bytes iguales a fusion_qkv_compuerta (se comprueba).
Ejes: lo ya afinado de fusion_qkv_compuerta queda fijo en su mejor valor; ejes nuevos para el nucleo compuerta+subida:
filas_gu [2, 4] (tiene que ser par), hilos_fila_gu [4, 8], hilos_grupo_gu [128, 256].
Guardas heredadas: gc.collect() antes de cargar, no carga con < 1,5 GB libres, < 60 GB/s no cuenta.
compara_con = 'mejora_fusion_qkv_compuerta' (7,80 ms). Objetivo: bajar de 7,6 ms (Ollama) con la misma precision.
PRECAUCION: ganancia estimada (~0,05-0,1 ms, 28 nucleos de ~2-4 us), no medida; el bucle decide SE QUEDA o SE RETIRA.
Nota: al cargar, ERRORES.txt muestra tambien la linea 'preparada' de mejora_fusion_qkv_compuerta (se reutiliza su carga).
No cambia piezas.py, piezas_v2.py, piezas_k.py, piezas_k2.py ni ninguna mejora anterior (solo las importa)."""
import os, sys, gc, time, types, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas_k2

NOMBRE = 'mejora_fusion_gu_silu'
BASE = 'mejora_fusion_qkv_compuerta'
MIN_GBS = 60.0

_FIN_VIEJO = "    if (l == 0 && f0 + r < R) y[f0 + r] = a[r];\n  }\n"
_FIN_NUEVO = ("  }\n"
              "  if (l == 0){\n"
              "    #pragma unroll\n"
              "    for (int r = 0; r + 1 < NR; r += 2)\n"
              "      if (f0 + r + 1 < R){ float gq = a[r]; y[(f0 + r) >> 1] = gq / (1.f + expf(-gq)) * a[r + 1]; }\n"
              "  }\n")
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


def _nucleo_silu(tipo, tpr, nr):
    if nr % 2:
        raise ValueError(f'filas_gu debe ser par (es {nr})')
    if (tpr, nr) not in _MODS:
        src = piezas_k2.SRC
        if src.count(_FIN_VIEJO) != 2:
            raise ValueError('no encontre el final de los nucleos q4k2/q6k2 en piezas_k2.SRC')
        src = src.replace(_FIN_VIEJO, _FIN_NUEVO).replace('void q4k2(', 'void q4k2_silu(').replace('void q6k2(', 'void q6k2_silu(')
        m = cp.RawModule(code=src.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[(tpr, nr)] = {'Q4_K': m.get_function('q4k2_silu'), 'Q6_K': m.get_function('q6k2_silu')}
    return _MODS[(tpr, nr)][tipo]


def _intercalar(m, I):
    fb = m.nsb * (144 if m.tipo == 'Q4_K' else 210)
    if m.R != 2 * I or m.W.size != 2 * I * fb:
        raise ValueError(f'{m.nombre}: tamano inesperado (R {m.R}, bytes {m.W.size}, esperado {2 * I * fb})')
    W2 = cp.ascontiguousarray(m.W.reshape(2, I, fb).transpose(1, 0, 2)).reshape(-1)
    if W2.nbytes != m.W.nbytes:
        raise ValueError(f'{m.nombre}: bytes cambiaron al intercalar')
    m.W = W2


def _plan_silu(self, B, gemv, cfg_gu):
    K = B._mod(); ops = []
    H, NQ, NKV, D, L, GQ, POS = B.H, B.NQ, B.NKV, B.D, B.L, B.GQ, B.POS
    x, xn = self.x, self.xn
    qv = self.qkv[:NQ * D]; kv = self.qkv[NQ * D:NQ * D + NKV * D]; vv = self.qkv[NQ * D + NKV * D:]
    tg, bg, ng = cfg_gu

    def gemv_gu(m):
        kn = _nucleo_silu(m.tipo, tg, ng)
        grupos = (m.R + ng - 1) // ng
        grid, args = ((grupos * tg + bg - 1) // bg,), (m.W, xn, self.hh, np.int32(m.R), np.int32(m.nsb))
        return lambda: kn(grid, (bg,), args)

    ops.append(lambda: K['copiar'](((H + 255) // 256,), (256,), (self.x0, x, np.int32(H))))
    esc, shm = np.float32(1 / np.sqrt(D)), self.nwp * (GQ * 2 + GQ * D) * 4
    for l, c in enumerate(self.capas):
        ops.append(lambda c=c, l=l: K['res_norma']((1,), (256,), (x, self.dd, c['an'], xn, np.int32(H), self.eps, np.int32(1 if l else 0))))
        ops.append(gemv(c['qkv'], xn, self.qkv))
        if c['v_aparte'] is not None:
            ops.append(gemv(c['v_aparte'], xn, vv))
        ops.append(lambda c=c: K['sesgo_rope'](((14 * 64 + 256 + 255) // 256,), (256,),
                   (qv, kv, vv, c['bq'], c['bk'], c['bv'], self.cs, self.sn, self.qh, c['K'], c['V'], np.int32(POS))))
        ops.append(lambda c=c: K['att1']((NKV, self.nt), (32 * self.nwp,),
                   (self.qh, c['K'], c['V'], self.pm, self.pl, self.po, np.int32(L), np.int32(self.trozo), esc), shared_mem=shm))
        ops.append(lambda: K['att2']((NQ,), (D,), (self.pm, self.pl, self.po, self.ao, np.int32(self.nt))))
        ops.append(gemv(c['o'], self.ao, self.o))
        ops.append(lambda c=c: K['res_norma']((1,), (256,), (x, self.o, c['fn'], xn, np.int32(H), self.eps, np.int32(1))))
        if c.get('gu_silu'):
            ops.append(gemv_gu(c['gu']))                      # compuerta + subida + SiLU*subida en UN nucleo
        elif 'gu' in c:
            gvv, uvv = self.gu[:self.I], self.gu[self.I:]
            ops.append(gemv(c['gu'], xn, self.gu))
            ops.append(lambda g=gvv, u=uvv: K['silu_mul'](((self.I + 255) // 256,), (256,), (g, u, self.hh, np.int32(self.I))))
        else:
            ops += [gemv(c['gt'], xn, self.gt), gemv(c['up'], xn, self.up)]
            ops.append(lambda: K['silu_mul'](((self.I + 255) // 256,), (256,), (self.gt, self.up, self.hh, np.int32(self.I))))
        ops.append(gemv(c['dn'], self.hh, self.dd))
    ops.append(lambda: K['res_norma']((1,), (256,), (x, self.dd, self.onorm, xn, np.int32(H), self.eps, np.int32(1))))
    ops.append(gemv(self.out, xn, self.logits))
    return ops


def _medir(self, cfg, rep=100):
    try:
        cp.cuda.Device().synchronize()
        clave = ('silu', int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']), int(cfg['filas_chicas']),
                 int(cfg['hilos_fila_bajada_q4']), int(cfg['hilos_fila_gu']), int(cfg['hilos_grupo_gu']), int(cfg['filas_gu']))
        if clave not in self.planes:
            self.planes[clave] = _plan_silu(self, self._B, self._gemv_v3(*clave[1:5]), clave[5:])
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
            self.logits.fill(0); self.hh.fill(0); hacer(); self.s.synchronize()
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
        fz = _cargar('base_fusion_qkv_para_gu_silu', 'fusion_qkv_compuerta.py')
        pz = fz.crear()                                   # carga pesos, referencia con matrices SEPARADAS, pega Q,K,V y g+u
        if not hasattr(pz, 'capas'):
            raise RuntimeError('no se pudo preparar la base fusion_qkv_compuerta (ver su linea en ERRORES.txt)')
        bytes_antes = pz.bytes
        n = 0
        for c in pz.capas:
            if 'gu' in c:
                _intercalar(c['gu'], pz.I); c['gu_silu'] = True; n += 1
        cp.get_default_memory_pool().free_all_blocks(); cp.cuda.Device().synchronize()
        if pz.bytes != bytes_antes:
            raise ValueError(f'los bytes cambiaron ({bytes_antes} -> {pz.bytes})')
        pz._B = fz._base()
        pz.nombre, pz.compara_con = NOMBRE, BASE
        pz.ejes = {'grafo': [1], 'hilos_fila_chicas': [16], 'hilos_grupo_chicas': [64], 'filas_chicas': [4],
                   'hilos_fila_bajada_q4': [4], 'filas_gu': [2, 4], 'hilos_fila_gu': [4, 8], 'hilos_grupo_gu': [128, 256]}
        pz.medir = types.MethodType(_medir, pz)
        _anota(f'AVISO (no es error): preparada; compuerta+subida+SiLU en un nucleo en {n} de 28 capas')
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
