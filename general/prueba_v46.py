"""Prueba de la PX v4.6 en la tarjeta: paquetes por medio ciclo de LI-1 (preparada por Claude, 20 oct 2026)."""
import sys, os, time, numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); os.chdir(AQUI)
import px_general as G, pxl
be = G.GPU(); print('Tarjeta:', be.cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), flush=True)
pb = pxl.cargar('ejemplos/li1_ritmo_k.pxl')
# 1) un sistema: los 10 primeros paquetes deben coincidir con los del procesador
Y, st = be.resolver(pb, np.float64, np.array([[0.1, -0.05, 0, 0, 1e-4]]), np.array([[1.0]]), 0, 2000, np.full(1, 1e-10), None, 1, 2000000)
pk = be.paquetes[0]; print('LI-1 k=1: paquetes', int(pk[0]), 'parado', int(pk[1]), 'en t', round(pk[2], 3))
for i in range(min(10, int(pk[0]))): q = pk[3+4*i:7+4*i]; print(f'  {i+1:2d} cruce {q[0]:9.4f} dura {q[1]:8.5f} amplitud {q[2]:.8f}')
# 2) integral en k con Gauss (32, 64, 128 corridas) y 20 000 al azar en 4D
def corre(pts, tol=1e-9):
    n = len(pts); Y0 = np.zeros((n, 5)); Y0[:, 0] = pts[:, 0]; Y0[:, 1] = pts[:, 1]; Y0[:, 4] = pts[:, 3]
    t0 = time.perf_counter(); Y, st = be.resolver(pb, np.float64, Y0, pts[:, 2:3], 0, 2000, np.full(n, tol), None, 1, 2000000); t = time.perf_counter()-t0
    pk = be.paquetes; m = pk[:, 0].astype(int)
    per = np.array([pk[i, 3+4*(m[i]-1)+1]+pk[i, 3+4*(m[i]-2)+1] if m[i] >= 2 else np.nan for i in range(n)])
    return per, t, (pk[:, 1] == 1).mean(), st[:, 0].mean()
for nn in (32, 64, 128):
    g, w = np.polynomial.legendre.leggauss(nn)
    pts = np.column_stack([np.full(nn, .1), np.full(nn, -.05), 1.0+0.1*g, np.full(nn, 1e-4)]); per, t, par, ev = corre(pts)
    print(f'Gauss en k, {nn:3d} corridas: periodo promedio {(w*per).sum()/2:.10f}  ({t:.2f} s)  [procesador: 28.98111477]')
rng = np.random.default_rng(0); N = 20000
caja = [(0.05, 0.15), (-0.10, 0.0), (0.9, 1.1), (1e-5, 2e-4)]
pts = np.column_stack([rng.uniform(lo, hi, N) for lo, hi in caja]); per, t, par, ev = corre(pts)
print(f'Al azar en 4D, {N} corridas: {np.nanmean(per):.6f} +- {np.nanstd(per)/np.sqrt(N):.1e}  en {t:.2f} s, paran solos {par:.0%}, {ev:.0f} evaluaciones por sistema')
print('LISTO')
