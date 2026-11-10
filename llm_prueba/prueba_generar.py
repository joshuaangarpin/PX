"""Busca el error de generar_px.py: compara cada parte nueva contra la referencia ya comprobada del bucle.
Escribe registro_prueba_generar.txt. No cambia nada."""
import os, sys, numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import generar_px as G

out = []
def p(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)

gen = G.GeneradorPX()
pz, s = gen.pz, gen.pz.s
B = pz._B
# 1) entrada: la fila 9707 de la tabla de fichas en la tarjeta contra la del procesador (x0 del bucle)
with s:
    gen.est.set(np.array([B.FICHA, B.POS], np.int32), stream=s)
    gen.k['embed_q6k']((1,), (256,), (pz.out.W, gen.est, pz.x, np.int32(B.H)))
    s.synchronize()
p('1. entrada (embed) error max:', float(cp.max(cp.abs(pz.x - pz.x0))), ' (debe ser ~0)')
# 2) cos/sin en la posicion 1023 contra los del bucle
cs0, sn0 = pz.cs.copy(), pz.sn.copy()
D = B.D
inv = 1e6 ** (-np.arange(0, D, 2, dtype=np.float64) / D); ang = B.POS * inv
cs_ok, sn_ok = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
with s:
    gen.k['rope_tabla']((1,), (D // 2,), (gen.est, gen.inv, pz.cs, pz.sn)); s.synchronize()
p('2. rope cos/sin error max:', float(np.abs(cp.asnumpy(pz.cs) - cs_ok).max()), float(np.abs(cp.asnumpy(pz.sn) - sn_ok).max()))
# 3) la palabra entera en la posicion 1023 con la memoria K/V aleatoria igual que la referencia
rs = cp.random.RandomState(11)
for c in pz.capas:
    c['K'][...] = rs.standard_normal((B.L, B.NKV, B.D), dtype=cp.float32).astype(cp.float16)
    c['V'][...] = rs.standard_normal((B.L, B.NKV, B.D), dtype=cp.float32).astype(cp.float16)
for modo in ('sin grafo', 'con grafo'):
    with s:
        gen.est.set(np.array([B.FICHA, B.POS], np.int32), stream=s)
        pz.logits.fill(0)
        if modo == 'sin grafo':
            gen._una()
        else:
            gen.grafo.launch(s)
        s.synchronize()
    err = float(cp.max(cp.abs(pz.logits - pz.ref)) / cp.max(cp.abs(pz.ref)))
    p(f'3. palabra completa ({modo}) contra la referencia: error {err:.2e}, misma palabra: {int(cp.argmax(pz.logits)) == pz.top},'
      f' est despues = {cp.asnumpy(gen.est).tolist()} (debe ser [{pz.top}, {B.POS + 1}])')
with open(os.path.join(AQUI, 'registro_prueba_generar.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(out) + '\n')
