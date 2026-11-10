"""MEJORA palabra_real3 (9 nov 2026, 05:15 Quebec, supervisor Claude).
Es palabra_real2 (pesos REALES Q4_K/Q6_K, misma cadena, misma referencia v1 hecha dos veces) con TRES cambios:

1) AFINA LO QUE NO SE HABIA AFINADO. En palabra_real2 las matrices chicas (Q, K, V, salida) usaban 128 hilos por
   grupo y 1 fila por grupo fijos, y la bajada Q4_K de ~14 capas usaba la MISMA configuracion que las chicas.
   Aqui son ejes propios: hilos_fila_chicas, hilos_grupo_chicas, filas_chicas y hilos_fila_bajada_q4.
   La compuerta/subida, la bajada Q6_K y la capa de palabras siguen con sus mejores de memoria.json.
   grafo queda siempre en 1 (en palabra_real2 el grafo gano en todas las rondas).

2) LIMPIA LA MEMORIA DE LA TARJETA ANTES DE CARGAR. Hallazgo (INDICE.txt, rondas 797-805): rondas enteras salieron
   ~16 veces mas lentas (palabra_real2 137 ms a 7 GB/s, atencion8192 0,26 ms en vez de 0,055) y duraron hasta 978 s.
   7 GB/s es velocidad del cable PCIe, no de la memoria de la tarjeta. Causa probable (PRECAUCION: no comprobada,
   no hay acceso a la tarjeta desde el supervisor): las piezas palabra_real/palabra_real2 guardan funciones (lambda)
   que apuntan a la propia pieza -> ciclo de referencias -> al sacarlas del _CACHE del bucle, Python NO las borra hasta
   que pasa el recolector de ciclos, y free_all_blocks() no puede liberar ~1,1 GB por copia. Con 6 GB, dos o tres copias
   viejas llenan la tarjeta y Windows pasa memoria a la RAM normal (todo va por PCIe).
   Arreglo: gc.collect() + free_all_blocks() antes de cargar; si quedan < 1,5 GB libres, no carga (lo anota).

3) NO ACEPTA MEDICIONES DE TARJETA LENTA: si una medicion da < 60 GB/s se anota 'inf' (no cuenta) con el motivo,
   para que memoria.json no se ensucie con 40-140 ms que no son del calculo.

compara_con = 'mejora_palabra_real2' (8,39 ms): SE QUEDA solo si gana a la palabra real anterior, no a la de prueba Q4_0.
Comprobacion: igual que palabra_real2 (151 936 salidas contra la cadena v1, error < 5e-3 y misma palabra elegida).
No cambia piezas.py, piezas_v2.py, piezas_k.py, piezas_k2.py ni mejoras/palabra_real2.py (solo la importa)."""
import os, sys, gc, time, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import piezas_k2

NOMBRE = 'mejora_palabra_real3'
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
    spec = importlib.util.spec_from_file_location('base_palabra_real2_para_v3', ruta)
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


def crear():
    try:
        libre = _limpiar()
        if libre < MIN_LIBRE_MB:
            raise MemoryError(f'solo {libre:.0f} MB libres en la tarjeta (hacen falta {MIN_LIBRE_MB}); '
                              'no se carga para no desbordar a la RAM')
        B = _base()

        class PalabraReal3(B.PalabraReal):
            def __init__(self):
                super().__init__()
                self.nombre, self.compara_con = NOMBRE, 'mejora_palabra_real2'
                self.ejes = {'grafo': [1], 'hilos_fila_chicas': [8, 16], 'hilos_grupo_chicas': [64, 128, 256],
                             'filas_chicas': [1, 2], 'hilos_fila_bajada_q4': [4, 8, 16]}

            def _gemv_v3(self, tpr_c, blk_c, nr_c, tpr_q4):
                def gemv(m, x, y):
                    if m.R >= 8000:
                        cfg = self.cfg_q4_grande if m.tipo == 'Q4_K' else self.cfg_q6_grande
                    elif m.tipo == 'Q6_K' and m.C > B.H:
                        cfg = self.cfg_q6_bajada
                    elif m.tipo == 'Q4_K' and m.C > B.H:          # bajada Q4_K: ahora con su propio eje
                        cfg = {'hilos_fila': tpr_q4, 'hilos_grupo': 64, 'filas': 1}
                    else:                                          # Q, K, V, salida
                        cfg = {'hilos_fila': tpr_c, 'hilos_grupo': blk_c, 'filas': nr_c}
                    tpr, blk, nr = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['filas']
                    k = piezas_k2._nucleo(m.tipo, tpr, nr)
                    grupos = (m.R + nr - 1) // nr
                    grid, args = ((grupos * tpr + blk - 1) // blk,), (m.W, x, y, np.int32(m.R), np.int32(m.nsb))
                    return lambda: k(grid, (blk,), args)
                return gemv

            def medir(self, cfg, rep=100):
                try:
                    cp.cuda.Device().synchronize()
                    clave = (int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']),
                             int(cfg['filas_chicas']), int(cfg['hilos_fila_bajada_q4']))
                    if clave not in self.planes:
                        self.planes[clave] = self._plan(self._gemv_v3(*clave))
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
                        _anota(f'{cfg}: tarjeta lenta ({ms:.1f} ms = {gbs:.0f} GB/s, libre {libre:.0f} de {total:.0f} MB); '
                               'probable memoria desbordada a la RAM o reloj bajo; inf ms, no cuenta')
                        return float('inf'), 0.0, err, True
                    return ms, gbs, err, True
                except Exception as e:
                    _anota(f'{cfg}: fallo al medir: {e!r}; inf ms, no cuenta')
                    return float('inf'), 0.0, float('nan'), True

        return PalabraReal3()
    except Exception as e:
        gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        return _Fallida(e)


class _Fallida:
    def __init__(self, e):
        self.nombre, self.por_palabra, self.bytes, self.compara_con = NOMBRE, 1, 1, 'mejora_palabra_real2'
        self.ejes = {'grafo': [1]}
        _anota(f'no se pudo preparar: {e!r}; se anota inf ms, no cuenta')

    def medir(self, cfg, rep=100):
        return float('inf'), 0.0, float('nan'), True
