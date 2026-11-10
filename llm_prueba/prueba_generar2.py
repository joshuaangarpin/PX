"""Segunda prueba: generar con pocas fichas, con y sin grafo, contra la referencia del procesador (' Paris. The')."""
import os, sys, numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import generar_px as G
out = []
def p(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
gen = G.GeneradorPX(); pz, s = gen.pz, gen.pz.s
ids = [785, 6722, 315, 9625, 374]          # 'The capital of France is' -> referencia CPU: [12095, 13, 576] (' Paris. The')
for modo in ('sin grafo', 'con grafo'):
    paso = gen._una if modo == 'sin grafo' else (lambda: gen.grafo.launch(s))
    with s:
        gen.est.set(np.array([ids[0], 0], np.int32), stream=s)
        for t in ids[1:]:
            paso(); s.synchronize()
            p(f'  {modo}: tras leer ficha, est = {cp.asnumpy(gen.est).tolist()}  top5 = {cp.asnumpy(cp.argsort(pz.logits)[-5:][::-1]).tolist()}')
            gen.est[0:1].set(np.array([t], np.int32), stream=s); s.synchronize()
        sal = []
        for _ in range(3):
            paso(); s.synchronize(); sal.append(int(cp.asnumpy(gen.est)[0]))
    p(f'{modo}: genero {sal} (la referencia del procesador dio [12095, 13, 576])')
open(os.path.join(AQUI, 'registro_prueba_generar.txt'), 'a', encoding='utf-8').write('\n'.join(out) + '\n')
