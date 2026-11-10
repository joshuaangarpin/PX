"""MEJORA fusion_salida_norma (9 nov 2026, 10:20 Quebec, supervisor Claude).
Es fusion_qkv_rope (pesos REALES Q4_K/Q6_K, mejor 7,6322 ms en r876) con UN cambio: desaparecen 56 nucleos res_norma
por palabra (de 57 queda solo el primero, el de la capa 0, que no suma nada).

Hoy, despues de la matriz de salida de la atencion (o) y despues de la bajada (dn), corre aparte res_norma:
un solo bloque de 256 hilos que hace x += y ; xn = x / rms(x) * g. Es un nucleo de ~6 KB: casi todo su costo es
arrancarlo y esperar a que termine la matriz anterior.
Aqui la propia matriz (o / dn) lo hace al final con la tecnica "el ultimo bloque en terminar" (igual que el ejemplo
threadFenceReduction de NVIDIA): cada bloque escribe su parte de y, hace __threadfence() y suma 1 a un contador;
el bloque que ve el contador en (bloques - 1) es el ultimo: ya estan TODAS las filas de y, asi que el hace
x += y y la norma (con la misma formula que res_norma) y pone el contador en 0 para la siguiente matriz.
Lecturas de y y x con __ldcg (directo de L2, sin copia vieja en L1).
Bajada de la capa l -> norma con el peso 'an' de la capa l+1; bajada de la ultima capa -> norma final (output_norm).
Mismos bytes, mismas cuentas en float (solo cambia el orden de la suma de cuadrados: 64-128 hilos en vez de 256,
diferencia ~1e-7). Comprobacion honesta: antes de comparar se BORRAN xn, o, dd y logits; las 151 936 salidas deben
coincidir con la referencia v1 (error < 5e-3) y la palabra elegida debe ser la misma.
Ejes: todo fijo en su mejor medido (memoria.json); eje nuevo hilos_grupo_chicas [64, 128] (ahora solo lo usa la
matriz o, y es el tamano del bloque que hace la norma al final).
compara_con = 'mejora_fusion_qkv_rope' (7,63 ms). PRECAUCION: ganancia estimada ~0,1-0,2 ms (56 nucleos), NO medida.
No compilado en el supervisor (sin tarjeta): si nvcc falla, se anota 'fallo al medir' e inf ms, sin romper nada.
No cambia piezas*.py ni ninguna mejora anterior (solo las importa)."""
import os, sys, gc, time, types, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas_k2

NOMBRE = 'mejora_fusion_salida_norma'
BASE = 'mejora_fusion_qkv_rope'
MIN_GBS = 60.0

_FIN_VIEJO = "    if (l == 0 && f0 + r < R) y[f0 + r] = a[r];\n  }\n"
_FIRMA_VIEJA = "float* __restrict__ y, int R, int nsb){"
_FIRMA_NUEVA = ("float* __restrict__ y, int R, int nsb, int* __restrict__ cnt, float* __restrict__ resid,\n"
                "    const float* __restrict__ gnorm, float* __restrict__ xnorm, float eps){")
_FIN_NUEVO = (
    "    if (l == 0 && f0 + r < R) y[f0 + r] = a[r];\n"
    "  }\n"
    "  __shared__ float red_[32];\n"
    "  __shared__ int ult_;\n"
    "  __threadfence();\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x == 0) ult_ = (atomicAdd(cnt, 1) == (int)gridDim.x - 1);\n"
    "  __syncthreads();\n"
    "  if (!ult_) return;\n"
    "  __threadfence();\n"
    "  float s_ = 0.f;\n"
    "  for (int i = threadIdx.x; i < R; i += blockDim.x){ float v = __ldcg(resid + i) + __ldcg(y + i); resid[i] = v; s_ += v * v; }\n"
    "  for (int o = 16; o > 0; o >>= 1) s_ += __shfl_xor_sync(0xffffffff, s_, o);\n"
    "  if ((threadIdx.x & 31) == 0) red_[threadIdx.x >> 5] = s_;\n"
    "  __syncthreads();\n"
    "  if (threadIdx.x < 32){\n"
    "    float t = threadIdx.x < (blockDim.x >> 5) ? red_[threadIdx.x] : 0.f;\n"
    "    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);\n"
    "    if (threadIdx.x == 0) red_[0] = t;\n"
    "  }\n"
    "  __syncthreads();\n"
    "  float inv = rsqrtf(red_[0] / R + eps);\n"
    "  for (int i = threadIdx.x; i < R; i += blockDim.x) xnorm[i] = resid[i] * inv * gnorm[i];\n"
    "  if (threadIdx.x == 0) *cnt = 0;\n")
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


def _nucleo_norma(tipo, tpr, nr):
    if (tpr, nr) not in _MODS:
        src = piezas_k2.SRC
        if src.count(_FIN_VIEJO) != 2 or src.count(_FIRMA_VIEJA) != 2:
            raise ValueError('no encontre la firma o el final de q4k2/q6k2 en piezas_k2.SRC')
        src = src.replace(_FIN_VIEJO, _FIN_NUEVO).replace(_FIRMA_VIEJA, _FIRMA_NUEVA)
        src = src.replace('void q4k2(', 'void q4k2_norma(').replace('void q6k2(', 'void q6k2_norma(')
        m = cp.RawModule(code=src.replace('{TPR}', str(tpr)).replace('{NR}', str(nr)), options=('-std=c++14',))
        _MODS[(tpr, nr)] = {'Q4_K': m.get_function('q4k2_norma'), 'Q6_K': m.get_function('q6k2_norma')}
    return _MODS[(tpr, nr)][tipo]


def _plan_norma(self, B, gemv, cfg_chicas, tpr_q4, cfg_gu, cfg_qkv, fg, qr):
    K = B._mod(); ops = []
    H, NQ, NKV, D, L, GQ, POS = B.H, B.NQ, B.NKV, B.D, B.L, B.GQ, B.POS
    x, xn = self.x, self.xn
    tg, bg, ng = cfg_gu
    tq, bq_, nq = cfg_qkv
    tpr_c, blk_c, nr_c = cfg_chicas

    def cfg_de(m):                                   # misma eleccion que _gemv_v3 de palabra_real3
        if m.tipo == 'Q6_K' and m.C > H:
            return self.cfg_q6_bajada
        if m.tipo == 'Q4_K' and m.C > H:
            return {'hilos_fila': tpr_q4, 'hilos_grupo': 64, 'filas': 1}
        return {'hilos_fila': tpr_c, 'hilos_grupo': blk_c, 'filas': nr_c}

    def gemv_norma(m, xin, y, gn):
        if m.R != H:
            raise ValueError(f'{m.nombre}: R {m.R} distinto de H {H}')
        cf = cfg_de(m)
        tpr, blk, nr = cf['hilos_fila'], cf['hilos_grupo'], cf['filas']
        if blk % 32:
            raise ValueError(f'hilos_grupo {blk} no es multiplo de 32')
        kn = _nucleo_norma(m.tipo, tpr, nr)
        grid = ((((m.R + nr - 1) // nr) * tpr + blk - 1) // blk,)
        args = (m.W, xin, y, np.int32(m.R), np.int32(m.nsb), self.cnt_norma, x, gn, xn, self.eps)
        return lambda: kn(grid, (blk,), args)

    def gemv_gu(m):
        kn = fg._nucleo_silu(m.tipo, tg, ng)
        grid = ((((m.R + ng - 1) // ng) * tg + bg - 1) // bg,)
        args = (m.W, xn, self.hh, np.int32(m.R), np.int32(m.nsb))
        return lambda: kn(grid, (bg,), args)

    def gemv_rope(m, off, c):
        kn = qr._nucleo_rope(m.tipo, tq, nq)
        grid = ((((m.R + nq - 1) // nq) * tq + bq_ - 1) // bq_,)
        args = (m.W, xn, self.qkv, np.int32(m.R), np.int32(m.nsb), np.int32(off), c['bqkv'],
                self.cs, self.sn, self.qh, c['K'], c['V'], np.int32(POS))
        return lambda: kn(grid, (bq_,), args)

    ops.append(lambda: K['copiar'](((H + 255) // 256,), (256,), (self.x0, x, np.int32(H))))
    c0 = self.capas[0]
    ops.append(lambda: K['res_norma']((1,), (256,), (x, self.dd, c0['an'], xn, np.int32(H), self.eps, np.int32(0))))
    esc, shm = np.float32(1 / np.sqrt(D)), self.nwp * (GQ * 2 + GQ * D) * 4
    n = len(self.capas)
    for l, c in enumerate(self.capas):
        ops.append(gemv_rope(c['qkv'], 0, c))
        if c['v_aparte'] is not None:
            ops.append(gemv_rope(c['v_aparte'], qr.NQK, c))
        ops.append(lambda c=c: K['att1']((NKV, self.nt), (32 * self.nwp,),
                   (self.qh, c['K'], c['V'], self.pm, self.pl, self.po, np.int32(L), np.int32(self.trozo), esc), shared_mem=shm))
        ops.append(lambda: K['att2']((NQ,), (D,), (self.pm, self.pl, self.po, self.ao, np.int32(self.nt))))
        ops.append(gemv_norma(c['o'], self.ao, self.o, c['fn']))          # salida + (x += o ; norma 'fn')
        if c.get('gu_silu'):
            ops.append(gemv_gu(c['gu']))
        elif 'gu' in c:
            gvv, uvv = self.gu[:self.I], self.gu[self.I:]
            ops.append(gemv(c['gu'], xn, self.gu))
            ops.append(lambda g=gvv, u=uvv: K['silu_mul'](((self.I + 255) // 256,), (256,), (g, u, self.hh, np.int32(self.I))))
        else:
            ops += [gemv(c['gt'], xn, self.gt), gemv(c['up'], xn, self.up)]
            ops.append(lambda: K['silu_mul'](((self.I + 255) // 256,), (256,), (self.gt, self.up, self.hh, np.int32(self.I))))
        gsig = self.capas[l + 1]['an'] if l + 1 < n else self.onorm
        ops.append(gemv_norma(c['dn'], self.hh, self.dd, gsig))          # bajada + (x += dd ; norma siguiente)
    ops.append(gemv(self.out, xn, self.logits))
    return ops


def _medir(self, cfg, rep=100):
    try:
        cp.cuda.Device().synchronize()
        clave = ('norma', int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']), int(cfg['filas_chicas']),
                 int(cfg['hilos_fila_bajada_q4']), int(cfg['hilos_fila_gu']), int(cfg['hilos_grupo_gu']), int(cfg['filas_gu']),
                 int(cfg['hilos_fila_qkv']), int(cfg['hilos_grupo_qkv']), int(cfg['filas_qkv']))
        if clave not in self.planes:
            self.planes[clave] = _plan_norma(self, self._B, self._gemv_v3(*clave[1:5]), clave[1:4], clave[4],
                                             clave[5:8], clave[8:11], self._fg, self._qr)
        plan = self.planes[clave]

        def palabra():
            for op in plan:
                op()
        with self.s:
            self.cnt_norma.fill(0)
            if clave not in self.grafos:
                palabra(); self.s.synchronize()
                self.s.begin_capture(); palabra(); self.grafos[clave] = self.s.end_capture()
            gr = self.grafos[clave]
            hacer = lambda: gr.launch(self.s)
            # borrar todo lo que estos nucleos deben escribir: asi no puede "acertar" con valores viejos
            self.logits.fill(0); self.hh.fill(0); self.qh.fill(0)
            self.xn.fill(0); self.o.fill(0); self.dd.fill(0); self.cnt_norma.fill(0)
            for c in self.capas:
                c['K'][self._B.POS].fill(0); c['V'][self._B.POS].fill(0)
            hacer(); self.s.synchronize()
            err = float(cp.max(cp.abs(self.logits - self.ref)) / (cp.max(cp.abs(self.ref)) + 1e-12))
            igual = int(cp.argmax(self.logits)) == self.top
            resto = int(self.cnt_norma.get()[0])
            for _ in range(3):
                hacer()
            e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record(self.s)
            for _ in range(rep):
                hacer()
            e1.record(self.s); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        if resto != 0:
            _anota(f'{cfg}: el contador del ultimo bloque quedo en {resto} (deberia ser 0); inf ms, no cuenta')
            return float('inf'), 0.0, err, True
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
        qr = _cargar('base_fusion_qkv_rope_para_norma', 'fusion_qkv_rope.py')
        pz = qr.crear()                                  # carga pesos, referencia v1, pega e intercala Q/K y g/u
        if not hasattr(pz, 'capas'):
            raise RuntimeError('no se pudo preparar la base fusion_qkv_rope (ver su linea en ERRORES.txt)')
        bytes_antes = pz.bytes
        H = pz._B.H
        for c in pz.capas:
            for k in ('o', 'dn'):
                if c[k].R != H:
                    raise ValueError(f'capa con {k} de {c[k].R} filas (se esperaban {H})')
        pz.cnt_norma = cp.zeros(1, dtype=cp.int32)
        if pz.bytes != bytes_antes:
            raise ValueError(f'los bytes cambiaron ({bytes_antes} -> {pz.bytes})')
        pz._qr = qr
        pz.planes, pz.grafos = {}, {}
        pz.nombre, pz.compara_con = NOMBRE, BASE
        pz.ejes = {'grafo': [1], 'hilos_fila_chicas': [16], 'hilos_grupo_chicas': [64, 128], 'filas_chicas': [4],
                   'hilos_fila_bajada_q4': [4], 'filas_gu': [4], 'hilos_fila_gu': [4], 'hilos_grupo_gu': [128],
                   'filas_qkv': [4], 'hilos_fila_qkv': [16], 'hilos_grupo_qkv': [64]}
        pz.medir = types.MethodType(_medir, pz)
        _anota('AVISO (no es error): preparada; salida y bajada hacen x += y + norma al final (56 res_norma menos por palabra)')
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
