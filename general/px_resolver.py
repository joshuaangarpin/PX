"""Resuelve un problema escrito en PXL con la PX general.
Uso:  python px_resolver.py ejemplos/robertson.pxl  [tolerancia] [sistemas]
Escribe NOMBRE_resultado.csv con el estado final de cada sistema (parametros + variables) y muestra el dictamen."""
import sys, os, time, numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import px_general as G
from pxl import cargar, leer, ErrorPXL

def main():
    if len(sys.argv) < 2: print(__doc__); return
    archivo = sys.argv[1]
    try: pb = cargar(archivo); d = leer(open(archivo, encoding='utf-8').read(), archivo)
    except ErrorPXL as e: print('ERROR EN EL PROBLEMA:', e); return
    tol = float(sys.argv[2]) if len(sys.argv) > 2 else (pb['TOL'] or 1e-6)
    try: be = G.GPU(); dev = be.cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception: be = G.CPUC(); dev = 'procesador (C99)'
    S = int(sys.argv[3]) if len(sys.argv) > 3 else (pb['SISTEMAS'] or (20000 if be.nombre == 'GPU' else 256))
    print(f'Problema {pb["NOMBRE"]}: {pb["NV"]} variables, {S} sistemas, tolerancia {tol:g}, en {dev}', flush=True)
    Y0 = pb['y0'](S); P = pb['params'](S); log = []; cuenta = [0]
    t0 = time.perf_counter(); Y, st, dic = G.px(be, pb, Y0, P, tol, log, pb['NOMBRE'], cuenta); sec = time.perf_counter()-t0
    print(f'Dictamen: {dic}   |   {sec:.2f} s   |   {cuenta[0]/S:.0f} evaluaciones por sistema')
    print('  ' + ' | '.join(log))
    nombres = [p[0] for p in d['params']] + d['vars']
    datos = np.c_[P[:, :len(d['params'])], Y] if d['params'] else Y
    salida = f'{pb["NOMBRE"]}_resultado.csv'
    np.savetxt(salida, datos, delimiter=',', header=','.join(nombres), comments='', fmt='%.17g')
    print('Resultados en', os.path.abspath(salida))

if __name__ == '__main__': main()
