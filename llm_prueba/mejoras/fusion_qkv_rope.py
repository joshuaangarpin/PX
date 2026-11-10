"""MEJORA fusion_qkv_rope (9 nov 2026, 08:20 Quebec, supervisor Claude).
Es fusion_gu_silu (pesos REALES Q4_K/Q6_K, mejor 7,6505 ms en r867) con UN cambio: desaparece el nucleo sesgo_rope
(28 nucleos por palabra). El sesgo + giro RoPE + guardado en la memoria K/V (half) se hace al final del nucleo Q+K+V.

Misma idea que ya funciono con compuerta+subida+SiLU: en la matriz pegada Q+K (primeras 1792 filas = 14 cabezas de
128) las filas de cada cabeza se INTERCALAN: fila 2i = dimension i, fila 2i+1 = dimension i+64 (las dos mitades que
RoPE NEOX gira juntas). Mismos bytes, solo otro orden. Con 'filas' par, el MISMO grupo de hilos tiene las dos y
escribe directo qh (Q) o K[pos] con la formula exacta de sesgo_rope (a = suma + sesgo; a*c - b*s ; b*c + a*s).
Las filas V (pegadas o en V aparte) no se intercalan: se les suma el sesgo y van a V[pos] en half.
Cada fila se suma igual que antes (mismo orden); el sesgo y el giro son las mismas cuentas en float: misma precision.
Comprobacion honesta: antes de comparar se BORRAN qh y K[pos], V[pos] de las 28 capas (asi no puede pasar con
valores viejos); las 151 936 salidas deben coincidir con la referencia v1 de matrices separadas (error < 5e-3) y la
palabra elegida debe ser la misma. Bytes iguales (se comprueba).
Ejes: lo ya afinado queda fijo en su mejor; ejes nuevos del nucleo Q+K+V: filas_qkv [2, 4] (par), hilos_fila_qkv [8, 16],
hilos_grupo_qkv [64, 128]. Guardas heredadas: no carga con < 1,5 GB libres, < 60 GB/s no cuenta.
compara_con = 'mejora_fusion_gu_silu' (7,65 ms). Objetivo: bajar de 7,6 ms (Ollama) con la misma precision.
PRECAUCION: ganancia estimada ~0,05-0,1 ms (28 nucleos pequenos), NO medida; el bucle decide SE QUEDA o SE RETIRA.
No cambia piezas*.py ni ninguna mejora anterior (solo las importa)."""
import os, sys, gc, time, types, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas_k2

NOMBRE = 'mejora_fusion_qkv_rope'
BASE = 'mejora_fusion_gu_silu'
MIN_GBS = 60.0
NQK = 1792                      # filas Q (12 x 128) + K (2 x 128)

_FIN_VIEJO = "    if (l == 0 && f0 + r < R) y[f0 + r] = a[r];\n  }\n"
_FIRMA_VIEJA = "float* __restrict__ y, int R, int nsb){"
_FIRMA_NUEVA = ("float* __restrict__ y, int R, int nsb, int off, const float* __restrict__ bias,\n"
                "    const float* __restrict__ cs, const float* __restrict__ sn, __half* __restrict__ qsal,\n"
                "    __half* __restrict__ Kc, __half* __restrict__ Vc, int pos){")
_FIN_NUEVO = (
    "  }\n"
    "  if (l == 0){\n"
    "    #pragma unroll\n"
    "    for (int r = 0; r < NR; r++){\n"
    "      int rr = f0 + r, g2 = rr + off;\n"
    "      if (rr < R){\n"
    "        if (g2 < 1792){\n"
    "          if ((r & 1) == 0 && r + 1 < NR && rr + 1 < R){\n"
    "            int h = g2 >> 7, i = (g2 & 127) >> 1, j = h * 128 + i;\n"
    "            float c = cs[i], s = sn[i];\n"
    "            float A = a[r] + bias[j], Bb = a[r + 1] + bias[j + 64];\n"
    "            if (h < 12){ qsal[j] = __float2half(A * c - Bb * s); qsal[j + 64] = __float2half(Bb * c + A * s); }\n"
    "            else { size_t o = ((size_t)pos * 2 + (h - 12)) * 128 + i;\n"
    "                   Kc[o] = __float2half(A * c - Bb * s); Kc[o + 64] = __float2half(Bb * c + A * s); }\n"
    "          }\n"
    "        } else {\n"
    "          Vc[(size_t)pos * 256 + (g2 - 1792)] = __float2half(a[r] + bias[g2]);\n"
    "        }\n"
    "      }\n"
    "    }\n"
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


def _nucleo_rope(tipo, tpr, nr):
    if nr % 2:
        raise ValueError(f'filas_qkv debe ser par (es {nr})')
    if (tpr, nr) not in _MODS:
        src = piezas_k2.SRC
        if src.count(_FIN_VIEJO) != 2 or src.count(_FIRMA_VIEJA) != 2:
            raise ValueError('no encontre la firma o el final de q4k2/q6k2 en piezas_k2.SRC')
        src = src.replace(_FIN_VIEJO, _FIN_NUEVO).replace(_FIRMA_VIEJA, _FIRMA_NUEVA)
        src = src.replace('void q4k2(', 'void q4k2_rope(').replace('void q6k2(', 'void q6k2_rope(')
        m = cp.RawModule(code=src.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[(tpr, nr)] = {'Q4_K': m.get_function('q4k2_rope'), 'Q6_K': m.get_function('q6k2_rope')}
    return _MODS[(tpr, nr)][tipo]


def _intercalar_qk(m):
    """dentro de cada una de las 14 cabezas Q/K: fila 2i = dim i, fila 2i+1 = dim i+64. V (si esta) no se toca."""
    fb = m.nsb * (144 if m.tipo == 'Q4_K' else 210)
    if m.R not in (NQK, NQK + 256) or m.W.size != m.R * fb:
        raise ValueError(f'{m.nombre}: tamano inesperado (R {m.R}, bytes {m.W.size})')
    qk = m.W[:NQK * fb].reshape(14, 2, 64, fb).transpose(0, 2, 1, 3).reshape(-1)
    W2 = cp.ascontiguousarray(cp.concatenate([qk, m.W[NQK * fb:]]))
    if W2.nbytes != m.W.nbytes:
        raise ValueError(f'{m.nombre}: bytes cambiaron al intercalar')
    m.W = W2


def _plan_rope(self, B, gemv, cfg_gu, cfg_qkv, fg):
    K = B._mod(); ops = []
    H, NQ, NKV, D, L, GQ, POS = B.H, B.NQ, B.NKV, B.D, B.L, B.GQ, B.POS
    x, xn = self.x, self.xn
    tg, bg, ng = cfg_gu
    tq, bq_, nq = cfg_qkv

    def gemv_gu(m):
        kn = fg._nucleo_silu(m.tipo, tg, ng)
        grid = ((((m.R + ng - 1) // ng) * tg + bg - 1) // bg,)
        args = (m.W, xn, self.hh, np.int32(m.R), np.int32(m.nsb))
        return lambda: kn(grid, (bg,), args)

    def gemv_rope(m, off, c):
        kn = _nucleo_rope(m.tipo, tq, nq)
        grid = ((((m.R + nq - 1) // nq) * tq + bq_ - 1) // bq_,)
        args = (m.W, xn, self.qkv, np.int32(m.R), np.int32(m.nsb), np.int32(off), c['bqkv'],
                self.cs, self.sn, self.qh, c['K'], c['V'], np.int32(POS))
        return lambda: kn(grid, (bq_,), args)

    ops.append(lambda: K['copiar'](((H + 255) // 256,), (256,), (self.x0, x, np.int32(H))))
    esc, shm = np.float32(1 / np.sqrt(D)), self.nwp * (GQ * 2 + GQ * D) * 4
    for l, c in enumerate(self.capas):
        ops.append(lambda c=c, l=l: K['res_norma']((1,), (256,), (x, self.dd, c['an'], xn, np.int32(H), self.eps, np.int32(1 if l else 0))))
        ops.append(gemv_rope(c['qkv'], 0, c))                       # Q+K(+V) + sesgo + RoPE + guardar en K/V
        if c['v_aparte'] is not None:
            ops.append(gemv_rope(c['v_aparte'], NQK, c))             # V aparte + sesgo + guardar en V
        ops.append(lambda c=c: K['att1']((NKV, self.nt), (32 * self.nwp,),
                   (self.qh, c['K'], c['V'], self.pm, self.pl, self.po, np.int32(L), np.int32(self.trozo), esc), shared_mem=shm))
        ops.append(lambda: K['att2']((NQ,), (D,), (self.pm, self.pl, self.po, self.ao, np.int32(self.nt))))
        ops.append(gemv(c['o'], self.ao, self.o))
        ops.append(lambda c=c: K['res_norma']((1,), (256,), (x, self.o, c['fn'], xn, np.int32(H), self.eps, np.int32(1))))
        if c.get('gu_silu'):
            ops.append(gemv_gu(c['gu']))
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
        clave = ('rope', int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']), int(cfg['filas_chicas']),
                 int(cfg['hilos_fila_bajada_q4']), int(cfg['hilos_fila_gu']), int(cfg['hilos_grupo_gu']), int(cfg['filas_gu']),
                 int(cfg['hilos_fila_qkv']), int(cfg['hilos_grupo_qkv']), int(cfg['filas_qkv']))
        if clave not in self.planes:
            self.planes[clave] = _plan_rope(self, self._B, self._gemv_v3(*clave[1:5]), clave[5:8], clave[8:11], self._fg)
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
            # borrar todo lo que este nucleo debe escribir: asi no puede "acertar" con valores viejos
            self.logits.fill(0); self.hh.fill(0); self.qh.fill(0)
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
        fg = _cargar('base_fusion_gu_silu_para_rope', 'fusion_gu_silu.py')
        pz = fg.crear()                                  # carga pesos, referencia v1 SEPARADA, pega Q,K,V y g+u, intercala g/u
        if not hasattr(pz, 'capas'):
            raise RuntimeError('no se pudo preparar la base fusion_gu_silu (ver su linea en ERRORES.txt)')
        bytes_antes = pz.bytes
        n3 = n2 = 0
        for c in pz.capas:
            _intercalar_qk(c['qkv'])
            c['bqkv'] = cp.ascontiguousarray(cp.concatenate([c['bq'], c['bk'], c['bv']]).astype(cp.float32))
            if c['bqkv'].size != NQK + 256:
                raise ValueError(f'sesgos de tamano inesperado ({c["bqkv"].size})')
            if c['v_aparte'] is None:
                n3 += 1
            else:
                n2 += 1
        cp.get_default_memory_pool().free_all_blocks(); cp.cuda.Device().synchronize()
        if pz.bytes != bytes_antes:
            raise ValueError(f'los bytes cambiaron ({bytes_antes} -> {pz.bytes})')
        pz._fg = fg
        pz.planes, pz.grafos = {}, {}                    # planes nuevos (los viejos usaban el orden sin intercalar)
        pz.nombre, pz.compara_con = NOMBRE, BASE
        pz.ejes = {'grafo': [1], 'hilos_fila_chicas': [16], 'hilos_grupo_chicas': [64], 'filas_chicas': [4],
                   'hilos_fila_bajada_q4': [4], 'filas_gu': [4], 'hilos_fila_gu': [4], 'hilos_grupo_gu': [128],
                   'filas_qkv': [2, 4], 'hilos_fila_qkv': [8, 16], 'hilos_grupo_qkv': [64, 128]}
        pz.medir = types.MethodType(_medir, pz)
        _anota(f'AVISO (no es error): preparada; Q+K+V + sesgo + RoPE en un nucleo: {n3} capas con V pegada, {n2} con V aparte')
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
