"""Lee los resultados de LI-1 y LI-2 y responde las mismas preguntas para los dos. No escribe nada fuera de esta carpeta."""
import os, numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
def leer(n):
    p = os.path.join(AQUI, n)
    if not os.path.exists(p): print('Falta', n); return None
    with open(p) as fh: cab = fh.readline().strip().split(',')
    return cab, np.loadtxt(p, delimiter=',', skiprows=1, ndmin=2)
print('=== LI-2 (una caida, R2 si) ===')
r = leer('li2_caida_resultado.csv')
if r:
    cab, D = r; c = {k: D[:, i] for i, k in enumerate(cab)}
    total = c['q'] + c['pr'] + c['f']
    print(f'Energia al inicio: 5446 | al final (q + proton + f): media {total.mean():.6f}  peor desvio {np.abs(total-5446).max():.2e}')
    print(f'Proton al final: 9 999 687 {c["pr"].mean():+.6f}  (deberia volver a 9 999 687)')
    print(f'Electron al llegar al centro: {c["q"].mean():.2e}  (deberia ser 0, entrego todo)')
    print(f'Carga del siguiente ciclo (fotones atras, R2): {c["f"].mean():.6f}  (deberia ser 5446: el ciclo se repite igual)')
print('=== LI-1 ===')
r = leer('li1_resultado.csv')
if r:
    cab, D = r; c = {k: D[:, i] for i, k in enumerate(cab)}
    print(f'{len(D)} sistemas. x final entre {c["x"].min():.3f} y {c["x"].max():.3f}; amplitud a entre {c["a"].min():.2e} y {c["a"].max():.2e}')
    print('LI-1 no tiene una cantidad que se conserve ni numeros fisicos que comparar con lo medido.')
