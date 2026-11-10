"""MEJORA fusion_qkv_compuerta (9 nov 2026, 06:20 Quebec, supervisor Claude).
Es palabra_real3 (pesos REALES Q4_K/Q6_K, 7,89 ms en r809) con UN cambio: menos nucleos por palabra, juntando matrices.

Idea (la misma que ya usa llama.cpp/Ollama, INFO_INTERNET punto 5): las matrices que leen la MISMA entrada se pegan
una debajo de otra (filas seguidas) y se hacen con UN solo nucleo:
  * Q (1536 filas) + K (256) + V (256)  -> una matriz de 2048 filas  (si las tres son del mismo tipo; si V es Q6_K
    y Q,K son Q4_K, se juntan solo Q+K -> 1792 filas y V va aparte).
  * compuerta (8960 filas) + subida (8960)  -> una matriz de 17 920 filas (si las dos son del mismo tipo).
Por que deberia ganar: (1) quita hasta 3 nucleos por capa (~84 de ~367 por palabra) y sus huecos dentro del grafo;
(2) K y V solos tienen 256 filas: muy pocos grupos de hilos para llenar la tarjeta (van lentos); dentro de una
matriz de 2048 filas se aprovechan mejor. NO cambia ninguna cuenta: cada fila se calcula igual que antes
(los nucleos piezas_k2 tratan cada fila por separado: fila r empieza en r * bytes_por_fila), solo cambia donde
se guarda la salida (q, k, v y compuerta, subida quedan como trozos seguidos de un mismo arreglo).
Comprobacion: la referencia v1 se calcula con las matrices ORIGINALES separadas (heredado de palabra_real2, dos veces
y debe ser repetible); despues se pegan las matrices y se borran las separadas. Las 151 936 salidas deben coincidir
(error relativo < 5e-3) y la palabra elegida debe ser la misma. Mismos bytes que palabra_real3 (mismos pesos).
Ejes: los de palabra_real3 alrededor de sus mejores (filas_chicas suma 4 porque ahora la matriz chica tiene 2048 filas).
Guardas heredadas de palabra_real3: gc.collect() antes de cargar, no carga con < 1,5 GB libres, y < 60 GB/s no cuenta.
compara_con = 'mejora_palabra_real3' (7,89 ms). Objetivo: bajar de 7,6 ms (Ollama) con la misma precision.
PRECAUCION: la ganancia es una prediccion (no medida); el bucle decide SE QUEDA o SE RETIRA.
No cambia piezas.py, piezas_v2.py, piezas_k.py, piezas_k2.py ni ninguna mejora anterior (solo importa palabra_real2)."""
import os, sys, gc, time, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas_k2

NOMBRE = 'mejora_fusion_qkv_compuerta'
BASE = 'mejora_palabra_real3'
MIN_GBS = 60.0
MIN_LIBRE_MB = 1500


def _anota(txt):
    try:
        with open(os.path.join(AQUI, 'resultados', 'ERRORES.txt'), 'a', encoding='utf-8') as fh:
            fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {NOMBRE}: {txt}\n')
    except OSError:
        pass


def _base():
    ruta = os.path.join(AQUI, 'mejoras', 'palabra_real2.py')
    spec = importlib.util.spec_from_file_location('base_palabra_real2_para_fusion', ruta)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _libre_mb():
    libre, total = cp.cuda.runtime.memGetInfo()
    return libre / 2**20, total / 2**20


def _limpiar():
    antes, total = _libre_mb()
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); cp.get_default_pinned_memory_pool().free_all_blocks()
    despues, _ = _libre_mb()
    if despues - antes > 100:
        _anota(f'AVISO (no es error): la limpieza libero {despues - antes:.0f} MB de la tarjeta '
               f'(libre {antes:.0f} -> {despues:.0f} MB de {total:.0f}); habia piezas viejas sin borrar')
    return despues


def _pegar(B, mats, nombre):
    """une matrices del mismo tipo y mismas columnas, una debajo de otra (filas seguidas)."""
    t, C = mats[0].tipo, mats[0].C
    if any(m.tipo != t or m.C != C for m in mats):
        raise ValueError(f'{nombre}: tipos o columnas distintos, no se pueden pegar')
    m = object.__new__(B.Mat)
    m.nombre, m.tipo, m.C, m.nsb = nombre, t, C, mats[0].nsb
    m.R = sum(x.R for x in mats)
    m.W = cp.concatenate([x.W.reshape(-1) for x in mats])
    m.bytes = sum(x.bytes for x in mats)
    if m.W.nbytes != m.bytes:
        raise ValueError(f'{nombre}: bytes pegados {m.W.nbytes} != {m.bytes}')
    return m


def crear():
    try:
        libre = _limpiar()
        if libre < MIN_LIBRE_MB:
            raise MemoryError(f'solo {libre:.0f} MB libres en la tarjeta (hacen falta {MIN_LIBRE_MB}); '
                              'no se carga para no desbordar a la RAM')
        B = _base()
        H, NQ, NKV, D, L, GQ, POS = B.H, B.NQ, B.NKV, B.D, B.L, B.GQ, B.POS

        class Fusion(B.PalabraReal):
            def __init__(self):
                super().__init__()                      # carga pesos y hace la referencia con matrices SEPARADAS
                self.nombre, self.compara_con = NOMBRE, BASE
                self.ejes = {'grafo': [1], 'hilos_fila_chicas': [8, 16], 'hilos_grupo_chicas': [64, 128],
                             'filas_chicas': [1, 2, 4], 'hilos_fila_bajada_q4': [4, 8]}
                bytes_antes = self.bytes
                self.qkv = cp.zeros(NQ * D + 2 * NKV * D, cp.float32)
                self.gu = cp.zeros(2 * self.I, cp.float32)
                self.n_qkv3 = self.n_qk2 = self.n_gu = 0
                for l, c in enumerate(self.capas):
                    q, k, v = c['q'], c['k'], c['v']
                    if q.tipo == k.tipo == v.tipo and q.C == k.C == v.C:
                        c['qkv'] = _pegar(B, [q, k, v], f'blk.{l}.qkv'); c['v_aparte'] = None; self.n_qkv3 += 1
                    elif q.tipo == k.tipo and q.C == k.C:
                        c['qkv'] = _pegar(B, [q, k], f'blk.{l}.qk'); c['v_aparte'] = v; self.n_qk2 += 1
                    else:
                        raise ValueError(f'capa {l}: Q y K de tipos distintos ({q.tipo}, {k.tipo})')
                    del c['q'], c['k'], c['v']                  # V aparte (si hay) queda solo en c['v_aparte']
                    if c['gt'].tipo == c['up'].tipo and c['gt'].C == c['up'].C and c['gt'].R == c['up'].R:
                        c['gu'] = _pegar(B, [c['gt'], c['up']], f'blk.{l}.gu'); del c['gt'], c['up']; self.n_gu += 1
                    cp.get_default_memory_pool().free_all_blocks()
                self.bytes = sum(m.bytes for c in self.capas for m in c.values() if isinstance(m, B.Mat)) \
                    + self.out.bytes + 28 * 2 * L * NKV * D * 2
                if self.bytes != bytes_antes:
                    raise ValueError(f'los bytes cambiaron al pegar ({bytes_antes} -> {self.bytes})')
                cp.cuda.Device().synchronize()

            def _gemv_v3(self, tpr_c, blk_c, nr_c, tpr_q4):
                def gemv(m, x, y):
                    if m.R >= 8000:
                        cfg = self.cfg_q4_grande if m.tipo == 'Q4_K' else self.cfg_q6_grande
                    elif m.tipo == 'Q6_K' and m.C > H:
                        cfg = self.cfg_q6_bajada
                    elif m.tipo == 'Q4_K' and m.C > H:
                        cfg = {'hilos_fila': tpr_q4, 'hilos_grupo': 64, 'filas': 1}
                    else:
                        cfg = {'hilos_fila': tpr_c, 'hilos_grupo': blk_c, 'filas': nr_c}
                    tpr, blk, nr = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['filas']
                    kn = piezas_k2._nucleo(m.tipo, tpr, nr)
                    grupos = (m.R + nr - 1) // nr
                    grid, args = ((grupos * tpr + blk - 1) // blk,), (m.W, x, y, np.int32(m.R), np.int32(m.nsb))
                    return lambda: kn(grid, (blk,), args)
                return gemv

            def _plan_fusion(self, gemv):
                K = B._mod(); ops = []
                x, xn = self.x, self.xn
                qv = self.qkv[:NQ * D]; kv = self.qkv[NQ * D:NQ * D + NKV * D]; vv = self.qkv[NQ * D + NKV * D:]
                gv, uv = self.gu[:self.I], self.gu[self.I:]
                ops.append(lambda: K['copiar'](((H + 255) // 256,), (256,), (self.x0, x, np.int32(H))))
                esc, shm = np.float32(1 / np.sqrt(D)), self.nwp * (GQ * 2 + GQ * D) * 4
                for l, c in enumerate(self.capas):
                    ops.append(lambda c=c, l=l: K['res_norma']((1,), (256,), (x, self.dd, c['an'], xn, np.int32(H), self.eps, np.int32(1 if l else 0))))
                    ops.append(gemv(c['qkv'], xn, self.qkv))              # Q,K(,V) en UN nucleo
                    if c['v_aparte'] is not None:
                        ops.append(gemv(c['v_aparte'], xn, vv))
                    ops.append(lambda c=c: K['sesgo_rope'](((14 * 64 + 256 + 255) // 256,), (256,),
                               (qv, kv, vv, c['bq'], c['bk'], c['bv'], self.cs, self.sn, self.qh, c['K'], c['V'], np.int32(POS))))
                    ops.append(lambda c=c: K['att1']((NKV, self.nt), (32 * self.nwp,),
                               (self.qh, c['K'], c['V'], self.pm, self.pl, self.po, np.int32(L), np.int32(self.trozo), esc), shared_mem=shm))
                    ops.append(lambda: K['att2']((NQ,), (D,), (self.pm, self.pl, self.po, self.ao, np.int32(self.nt))))
                    ops.append(gemv(c['o'], self.ao, self.o))
                    ops.append(lambda c=c: K['res_norma']((1,), (256,), (x, self.o, c['fn'], xn, np.int32(H), self.eps, np.int32(1))))
                    if 'gu' in c:
                        ops.append(gemv(c['gu'], xn, self.gu))            # compuerta + subida en UN nucleo
                        ops.append(lambda: K['silu_mul'](((self.I + 255) // 256,), (256,), (gv, uv, self.hh, np.int32(self.I))))
                    else:
                        ops += [gemv(c['gt'], xn, self.gt), gemv(c['up'], xn, self.up)]
                        ops.append(lambda: K['silu_mul'](((self.I + 255) // 256,), (256,), (self.gt, self.up, self.hh, np.int32(self.I))))
                    ops.append(gemv(c['dn'], self.hh, self.dd))
                ops.append(lambda: K['res_norma']((1,), (256,), (x, self.dd, self.onorm, xn, np.int32(H), self.eps, np.int32(1))))
                ops.append(gemv(self.out, xn, self.logits))
                return ops

            def medir(self, cfg, rep=100):
                try:
                    cp.cuda.Device().synchronize()
                    clave = (int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']),
                             int(cfg['filas_chicas']), int(cfg['hilos_fila_bajada_q4']))
                    if clave not in self.planes:
                        self.planes[clave] = self._plan_fusion(self._gemv_v3(*clave))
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
                    if not (err < 5e-3 and igual):
                        _anota(f'{cfg}: NO coincide con la cadena v1 (error {err:.2e}, misma palabra: {igual}); inf ms, no cuenta')
                        return float('inf'), 0.0, err, True
                    gbs = self.bytes / ms / 1e6
                    if gbs < MIN_GBS:
                        libre, total = _libre_mb()
                        _anota(f'{cfg}: tarjeta lenta ({ms:.1f} ms = {gbs:.0f} GB/s, libre {libre:.0f} de {total:.0f} MB); inf ms, no cuenta')
                        return float('inf'), 0.0, err, True
                    return ms, gbs, err, True
                except Exception as e:
                    _anota(f'{cfg}: fallo al medir: {e!r}; inf ms, no cuenta')
                    return float('inf'), 0.0, float('nan'), True

        pz = Fusion()
        _anota(f'AVISO (no es error): preparada; capas con Q+K+V juntas {pz.n_qkv3}, solo Q+K {pz.n_qk2}, '
               f'compuerta+subida juntas {pz.n_gu} de 28')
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
