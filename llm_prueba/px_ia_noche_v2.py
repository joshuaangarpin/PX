"""PX-IA DE NOCHE v2 (8 nov 2026) - copia mejorada; la v1 (px_ia_noche.py) queda intacta.
Cambios v2: limite total en GB con PARTES de 20 MB (cada parte con su resumen corto); pieza nueva PALABRA COMPLETA
(con y sin grafo CUDA); carga MEJORAS de la carpeta mejoras/ y se queda con ellas solo si ganan.
Original: rondas en bucle que aprenden de todas las anteriores.
Cada ronda:
  1. lee la memoria (resultados/memoria.json) con lo mejor encontrado de cada pieza;
  2. elige 2 piezas: primero las que nunca se han probado; despues las que menos rondas llevan o las mas inestables;
  3. si la pieza es nueva: prueba todas las combinaciones; si ya tiene memoria: 30 combinaciones al azar + "derivada medida"
     desde la mejor (mueve un ajuste a la vez) + repite la mejor 10 veces (para ver si la tarjeta se calienta o cambia);
  4. comprueba cada resultado contra la cuenta normal (si da distinto no cuenta);
  5. guarda resultados/ronda_NNNN/ (pruebas.csv, resumen.txt), suma una linea a resultados/INDICE.txt y actualiza ESTADO_ACTUAL.txt.
Se detiene sola si: la carpeta resultados pasa de LIMITE_MB, o pasan LIMITE_HORAS, o existe el archivo PARAR.txt.
Claude revisa por numero de ronda: INDICE.txt (una linea por ronda) y ESTADO_ACTUAL.txt (corto)."""
import os, sys, json, time, random, itertools, traceback
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import piezas as P, piezas_v2 as P2, importlib.util, glob
RES = os.path.join(AQUI, 'resultados'); os.makedirs(RES, exist_ok=True)
LIMITE_MB = float(os.environ.get('LIMITE_MB', 10000)); PARTE_MB = float(os.environ.get('PARTE_MB', 20)); LIMITE_HORAS = float(os.environ.get('LIMITE_HORAS', 10)); PAUSA = float(os.environ.get('PAUSA_S', 15))
MEM = os.path.join(RES, 'memoria.json')
def tam_mb():
    t = 0
    for r, _, fs in os.walk(RES):
        for f in fs: t += os.path.getsize(os.path.join(r, f))
    return t / 1e6
def tam_dir(d):
    t = 0
    for r, _, fs in os.walk(d):
        for f in fs: t += os.path.getsize(os.path.join(r, f))
    return t / 1e6
def cerrar_parte(m, parte, d):
    rondas = sorted(x for x in os.listdir(d) if x.startswith('ronda_'))
    txt = [f'PARTE {parte} CERRADA ({time.strftime("%Y-%m-%d %H:%M:%S")}) - {tam_dir(d):.1f} MB - rondas {rondas[0][6:]} a {rondas[-1][6:]}'] + estado(m)
    open(os.path.join(d, 'RESUMEN_PARTE.txt'), 'w', encoding='utf-8').write('\n'.join(txt) + '\n')
    with open(os.path.join(RES, 'PARTES.txt'), 'a', encoding='utf-8') as fh: fh.write(txt[0] + '\n')
def cargar():
    if os.path.exists(MEM):
        with open(MEM) as fh: return json.load(fh)
    return {'rondas': 0, 'piezas': {}}
def guardar(m):
    tmp = MEM + '.tmp'
    with open(tmp, 'w') as fh: json.dump(m, fh, indent=1)
    os.replace(tmp, MEM)                                  # escritura segura: un corte no rompe la memoria
_CACHE = {}
MEJORAS = {}
def cargar_mejoras():
    for f in sorted(glob.glob(os.path.join(AQUI, 'mejoras', '*.py'))):
        nom = 'mejora_' + os.path.splitext(os.path.basename(f))[0]
        if nom in MEJORAS: continue
        try:
            spec = importlib.util.spec_from_file_location(nom, f); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            MEJORAS[nom] = mod
        except Exception as e:
            with open(os.path.join(RES, 'ERRORES.txt'), 'a', encoding='utf-8') as fh: fh.write(f'mejora {f} no carga: {e}\n')
def todas(m):
    t = list(P.TODAS)
    if all(n in m['piezas'] for n in P2.PiezaPalabra.REQUIERE): t.append('palabra')
    return t + list(MEJORAS)
def pieza(n, m=None):
    if n not in _CACHE:
        if len(_CACHE) >= 2 or n == 'palabra':            # pocas piezas en la tarjeta a la vez (memoria de 6 GB)
            _CACHE.clear(); cp.get_default_memory_pool().free_all_blocks()
        if n == 'palabra': _CACHE[n] = P2.PiezaPalabra(m, P.crear)
        elif n in MEJORAS: _CACHE[n] = MEJORAS[n].crear()
        else: _CACHE[n] = P.crear(n)
    return _CACHE[n]
def elegir(m):
    nuevas = [n for n in todas(m) if n not in m['piezas']]
    if nuevas: return nuevas[:2]
    def prioridad(n):
        d = m['piezas'][n]; return (d['rondas'], -d.get('variacion', 0))
    return sorted(todas(m), key=prioridad)[:2]
def una_ronda(m, num, carpeta):
    filas, lineas = [], []
    for nombre in elegir(m):
        pz = pieza(nombre, m); ejes = pz.ejes; d = m['piezas'].get(nombre)
        def probar(cfg, fase, rep=100):
            t = time.perf_counter()
            try: ms, gbs, err, ok = pz.medir(cfg, rep)
            except Exception as e: ms, gbs, err, ok = float('nan'), 0.0, float('nan'), False
            f = {'ronda': num, 'pieza': nombre, 'fase': fase, **cfg, 'ms': ms, 'GBs': gbs, 'error': err, 'correcta': ok, 's': round(time.perf_counter() - t, 3)}
            filas.append(f); return f
        todas = [dict(zip(ejes, v)) for v in itertools.product(*ejes.values())]
        if d is None: cand = todas                                        # pieza nueva: todo
        else: cand = random.sample(todas, min(30, len(todas))) + [d['mejor']]
        for c in cand: probar(c, 'A')
        ok = sorted([f for f in filas if f['pieza'] == nombre and f['correcta']], key=lambda f: f['ms'])
        if not ok: lineas.append(f'{nombre}: ninguna combinacion correcta'); continue
        def med(cfg, n=5): xs = [probar(cfg, 'B', 200) for _ in range(n)]; xs = [f['ms'] for f in xs if f['correcta']]; return float(np.median(xs)) if xs else float('inf')
        top = []
        for f in ok[:4]:
            c = {k: f[k] for k in ejes}
            if c not in [t[0] for t in top]: top.append((c, med(c)))
        mejor, mejor_ms = min(top, key=lambda t: t[1])
        mejoro = True
        while mejoro:                                                     # derivada medida
            mejoro = False
            for eje, vals in ejes.items():
                i = vals.index(mejor[eje])
                for j in (i - 1, i + 1):
                    if 0 <= j < len(vals):
                        c = dict(mejor); c[eje] = vals[j]; v = med(c, 3)
                        if v < mejor_ms * 0.99: mejor, mejor_ms, mejoro = c, v, True
        reps = [probar(mejor, 'D', 200)['ms'] for _ in range(10)]
        var = 100 * (max(reps) - min(reps)) / np.median(reps)
        antes = d['ms'] if d else None
        if d is None or mejor_ms < d['ms']:
            m['piezas'][nombre] = {'mejor': mejor, 'ms': mejor_ms, 'GBs': pz.bytes / mejor_ms / 1e6, 'por_palabra': pz.por_palabra,
                                   'rondas': (d['rondas'] if d else 0) + 1, 'variacion': var, 'ronda_mejor': num}
        else:
            d['rondas'] += 1; d['variacion'] = var
        base = getattr(pz, 'compara_con', None)
        if base and base in m['piezas']:
            gana = mejor_ms < m['piezas'][base]['ms']
            m['piezas'][nombre]['veredicto'] = ('SE QUEDA: gana a ' if gana else 'SE RETIRA: no gana a ') + f"{base} ({m['piezas'][base]['ms']:.4f} ms)"
            lineas.append(f"MEJORA {nombre}: {m['piezas'][nombre]['veredicto']}")
        cambio = '' if antes is None else f' (antes {antes:.4f} ms, {100*(mejor_ms-antes)/antes:+.1f} %)'
        lineas.append(f'{nombre}: {mejor} -> {mejor_ms:.4f} ms, {pz.bytes/mejor_ms/1e6:.0f} GB/s, variacion {var:.0f} %{cambio}')
    claves = []
    for f in filas:
        for k in f:
            if k not in claves: claves.append(k)
    with open(os.path.join(carpeta, 'pruebas.csv'), 'w') as fh:
        fh.write(','.join(claves) + '\n')
        for f in filas: fh.write(','.join(str(f.get(k, '')) for k in claves) + '\n')
    malas = sum(not f['correcta'] for f in filas)
    return lineas, len(filas), malas
def estado(m):
    p = m['piezas']; L = []
    for n in todas(m):
        if n in p: L.append(f'{n:16s} {p[n]["ms"]:.4f} ms  {p[n]["GBs"]:5.0f} GB/s  x{p[n]["por_palabra"]:2d}  rondas {p[n]["rondas"]:3d}  variacion {p[n].get("variacion",0):3.0f} %  mejor desde ronda {p[n]["ronda_mejor"]}  {p[n]["mejor"]}')
        else: L.append(f'{n:16s} todavia sin probar')
    if all(k in p for k in ('mlp', 'qkv', 'salida_atencion', 'capa_final', 'atencion1024')):
        tot = 28*(p['mlp']['ms'] + p['qkv']['ms'] + p['salida_atencion']['ms'] + p['atencion1024']['ms']) + p['capa_final']['ms']
        if 'palabra' in p: L.append(f"\nPALABRA COMPLETA MEDIDA (28 capas + capa final, en la tarjeta): {p['palabra']['ms']:.2f} ms con {p['palabra']['mejor']} | Ollama: 7.6 ms")
        L.append(f'\nESTIMADO por palabra (memoria de 1 024): {tot:.2f} ms de calculo | Ollama completo: 7.6 ms | falta el costo de arrancar ~200 nucleos por palabra (~1 ms)')
    return L
def main():
    t0 = time.time()
    while True:
        if os.path.exists(os.path.join(AQUI, 'PARAR.txt')): print('Encontre PARAR.txt: me detengo.'); return 3
        if tam_mb() > LIMITE_MB: print(f'La carpeta resultados paso de {LIMITE_MB} MB: me detengo para no sobrecargar la revision.'); return 3
        if (time.time() - t0) / 3600 > LIMITE_HORAS: print(f'Pasaron {LIMITE_HORAS} h: me detengo.'); return 3
        cargar_mejoras()
        m = cargar(); num = m['rondas'] + 1; parte = m.get('parte', 1)
        dir_parte = os.path.join(RES, f'parte_{parte:03d}')
        if os.path.isdir(dir_parte) and tam_dir(dir_parte) > PARTE_MB:      # cierra la parte llena y abre otra
            cerrar_parte(m, parte, dir_parte); parte += 1; m['parte'] = parte; guardar(m); dir_parte = os.path.join(RES, f'parte_{parte:03d}')
        carpeta = os.path.join(dir_parte, f'ronda_{num:04d}'); os.makedirs(carpeta, exist_ok=True)
        ti = time.perf_counter()
        lineas, npr, malas = una_ronda(m, num, carpeta)
        dur = time.perf_counter() - ti; m['rondas'] = num; guardar(m)
        hora = time.strftime('%Y-%m-%d %H:%M:%S')
        res = [f'RONDA {num} - {hora} - {npr} pruebas en {dur:.0f} s - incorrectas: {malas}'] + lineas
        open(os.path.join(carpeta, 'resumen.txt'), 'w', encoding='utf-8').write('\n'.join(res) + '\n')
        with open(os.path.join(RES, 'INDICE.txt'), 'a', encoding='utf-8') as fh:
            fh.write(f'ronda {num:04d} | {hora} | {npr} pruebas, {dur:.0f} s, incorrectas {malas} | ' + ' || '.join(lineas) + '\n')
        est = [f'ESTADO DESPUES DE LA RONDA {num} ({hora}) - carpeta resultados: {tam_mb():.1f} MB de {LIMITE_MB} MB'] + estado(m)
        open(os.path.join(RES, 'ESTADO_ACTUAL.txt'), 'w', encoding='utf-8').write('\n'.join(est) + '\n')
        print('\n'.join(res), flush=True)
        time.sleep(PAUSA)                                                 # descanso para que la tarjeta no se caliente
if __name__ == '__main__':
    try: sys.exit(main())
    except Exception:
        with open(os.path.join(RES, 'ERRORES.txt'), 'a', encoding='utf-8') as fh: fh.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n' + traceback.format_exc() + '\n')
        sys.exit(1)
