"""COMPARACION: PX general (v4.6) contra otras formas de resolver lo mismo.
Mismos 4 problemas estandar, 20 000 sistemas, tolerancias 1e-6 y 1e-8, misma tarjeta.
  1. PX            : tu motor (px_general.py, modo PX completo: elige motor, Reviewer, memoria)
  2. CuPy DOPRI5   : lo que escribiria una persona con CuPy: Runge-Kutta 5(4) adaptativo, todos los sistemas a la vez
  3. SciPy LSODA   : el resolvedor estandar de Python en el procesador (cambia solo entre rigido y no rigido).
                     Se corre en los 32 sistemas de referencia y el tiempo se multiplica por 20000/32 (ESTIMADO).
Precision: error relativo del PEOR de los 32 sistemas contra la referencia SciPy Radau 1e-12 (la misma de siempre).
Ninguna cifra de este archivo esta escrita a mano: todo sale de la corrida."""
import os, sys, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import px_general as G
from problemas import PROBLEMAS

def dopri_cupy(cp, pb, Y0, P, t0, t1, rtol, atol, maxit=20000, maxseg=60.0):
    S = Y0.shape[0]; y = cp.asarray(Y0.T.copy()); p = cp.asarray(P.T.copy())
    def f(t, z):
        v = pb['RHS_PY'](t, z, p)
        return cp.stack([x if isinstance(x, cp.ndarray) else cp.full(S, float(x)) for x in v])
    c = [0, 1/5, 3/10, 4/5, 8/9, 1, 1]
    a = [[], [1/5], [3/40, 9/40], [44/45, -56/15, 32/9], [19372/6561, -25360/2187, 64448/6561, -212/729],
         [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656], [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]]
    e = [71/57600, 0, -71/16695, 71/1920, -17253/339200, 22/525, -1/40]
    t = cp.full(S, float(t0)); h = cp.full(S, (t1-t0)*1e-3); hecho = cp.zeros(S, bool); nf = cp.zeros(S)
    ini = time.perf_counter(); it = 0
    for it in range(maxit):
        if bool(hecho.all()) or time.perf_counter()-ini > maxseg: break
        h = cp.minimum(h, t1-t); k = []
        for s in range(7):
            yi = y + h*sum(a[s][j]*k[j] for j in range(s)) if s else y
            k.append(f(t+c[s]*h, yi))
        y5 = y + h*sum(a[6][j]*k[j] for j in range(6)); err = h*sum(e[j]*k[j] for j in range(7))
        sc = atol + rtol*cp.maximum(cp.abs(y), cp.abs(y5)); en = cp.sqrt(cp.mean((err/sc)**2, 0))
        en = cp.where(cp.isfinite(en), en, 1e9)
        ok = (en <= 1) & ~hecho
        y = cp.where(ok, y5, y); t = cp.where(ok, t+h, t); nf = nf + cp.where(~hecho, 6, 0)
        fac = cp.clip(0.9*cp.maximum(en, 1e-10)**-0.2, 0.2, 5.0); h = cp.where(~hecho, h*fac, h)
        hecho = hecho | (t >= t1 - 1e-12*(abs(t1)+1))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(y.T), cp.asnumpy(hecho), float(cp.asnumpy(nf).mean()), it+1

def lsoda(pb, Y0, P, rtol, atol):
    from scipy.integrate import solve_ivp
    out = []; ok = []; nf = 0
    for y, pp in zip(Y0, P):
        s = solve_ivp(lambda t, z: pb['RHS_PY'](t, z, pp), (pb['T0'], pb['T1']), y, method='LSODA', rtol=rtol, atol=atol)
        out.append(s.y[:, -1]); ok.append(s.success); nf += s.nfev
    return np.array(out), np.array(ok), nf/len(Y0)

def main():
    be = G.GPU(); cp = be.cp
    print('Tarjeta:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), flush=True)
    S = 20000
    print('problema | tol | metodo | error_peor_de_32 | dentro_de_tol | evals_por_sistema | no_terminaron | segundos', flush=True)
    filas = []
    for nombre, pb in PROBLEMAS.items():
        Y0 = pb['y0'](S); P = pb['params'](S); idx = np.linspace(0, S-1, 32).astype(int)
        R = np.load(f'pxg_ref_{nombre}_{S}.npy'); esc = G.escala(R)
        for tol in (1e-6, 1e-8):
            # 1) PX (una corrida de calentamiento para compilar; se mide la segunda)
            G.px(be, pb, Y0[:256], P[:256], tol, [], nombre+'_calienta')
            log = []; cuenta = [0]; t0 = time.perf_counter()
            Y, st, dic = G.px(be, pb, Y0, P, tol, log, nombre, cuenta); seg = time.perf_counter()-t0
            ok = st[:, 2] >= 0; err = G.error(Y[idx][ok[idx]], R[ok[idx]], esc) if ok[idx].any() else float('nan')
            filas.append((nombre, tol, 'PX v4.6', err, cuenta[0]/S, int((~ok).sum()), seg))
            # 2) CuPy DOPRI5
            dopri_cupy(cp, pb, Y0[:64], P[:64], pb['T0'], pb['T1'], tol, tol*1e-3, 3)   # calentamiento
            t0 = time.perf_counter(); Yc, hc, nfc, it = dopri_cupy(cp, pb, Y0, P, pb['T0'], pb['T1'], tol, tol*1e-3); seg = time.perf_counter()-t0
            okc = hc & np.isfinite(Yc).all(1); err = G.error(Yc[idx][okc[idx]], R[okc[idx]], esc) if okc[idx].any() else float('nan')
            filas.append((nombre, tol, 'CuPy DOPRI5', err, nfc, int((~okc).sum()), seg))
            # 3) SciPy LSODA en 32 sistemas, tiempo estimado para 20000
            t0 = time.perf_counter(); Yl, okl, nfl = lsoda(pb, Y0[idx], P[idx], tol, tol*1e-3); seg = (time.perf_counter()-t0)*S/32
            err = G.error(Yl[okl], R[okl], esc) if okl.any() else float('nan')
            filas.append((nombre, tol, 'SciPy LSODA (CPU, estimado)', err, nfl, int((~okl).sum()), seg))
            for f in filas[-3:]:
                print(f'{f[0]} | {f[1]:g} | {f[2]} | {f[3]:.2e} | {"SI" if f[3] <= f[1] else "NO"} | {f[4]:.0f} | {f[5]} | {f[6]:.3f}', flush=True)
    print('\nRESUMEN (veces mas rapido que la PX; menos de 1 = la PX es mas lenta):', flush=True)
    for nombre in PROBLEMAS:
        for tol in (1e-6, 1e-8):
            g = {f[2]: f for f in filas if f[0] == nombre and f[1] == tol}; px_ = g['PX v4.6'][6]
            otros = ', '.join(f'{k}: PX {v[6]/px_:.0f}x mas rapida' + ('' if v[3] <= tol and v[5] == 0 else ' (y no cumplio la precision)') for k, v in g.items() if k != 'PX v4.6')
            print(f'{nombre} {tol:g}: {otros}', flush=True)

if __name__ == '__main__': main()
