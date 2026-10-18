"""PX-GPU: motor DOP853 con escalones de PRECISION y VRAM, para tarjeta grafica (CuPy) o procesador (NumPy).
Problema: B cadenas FPU independientes (N=256), golpeadas cada 10 unidades, T=100 (problema A, amplitudes al azar por cadena).
Modos:
  f64  : todo en 64 bits (lo normal)
  f32  : todo en 32 bits (lo que hace la IA para ir rapido)
  mix  : estado guardado en 64 bits, fuerza calculada en 32 bits (precision mixta)
  px   : la PX elige sola: prueba el primer bloque, mide el error de cada escalon y se queda con el mas barato
         que cumple; ademas calibra el colchon de tolerancia (objetivo: error = 20% de lo pedido).
Uso:  python px_gpu.py            (prueba completa, escribe px_gpu_res.csv)
      python px_gpu.py --cpu      (forzar procesador)
"""
import sys, time, os, json
import numpy as np
from scipy.integrate._ivp import dop853_coefficients as C

GPU = False
if '--cpu' not in sys.argv:
    try:
        import cupy as cp
        cp.zeros(1).sum(); xp = cp; GPU = True
    except Exception as e:
        print('Sin tarjeta (CuPy no disponible):', e); xp = np
else:
    xp = np

def sync():
    if GPU: xp.cuda.Stream.null.synchronize()

N, TF, G = 256, 100., .6
NS = C.N_STAGES
A = C.A[:NS, :NS]; Bv = C.B; E3 = C.E3; E5 = C.E5

def make_problem(B, seed=0):
    i = np.arange(N); c = .25*(N-1); z = (i-c)/5; g = np.exp(-.5*z*z)
    y0 = np.r_[.18*g*np.cos(.55*(i-c)), .08*g*np.sin(.55*(i-c))]
    prof = np.exp(-.5*((i-64)/3.)**2)*np.cos(.8*(i-64))
    rng = np.random.default_rng(seed)
    amps = .8+.4*rng.random((10, B))
    Y0 = np.tile(y0, (B, 1)); Y0[:, :N] *= (.9+.2*rng.random((B, 1)))
    return Y0, prof, amps

NFEV = [0]
def f(y):
    NFEV[0] += 1
    x, v = y[:, :N], y[:, N:]
    z = xp.zeros((y.shape[0], 1), y.dtype)
    d = xp.diff(xp.concatenate([z, x, z], 1), axis=1); F = d+d*d*d
    return xp.concatenate([v, F[:, 1:]-F[:, :-1]-G*v], 1)

def fmix(y, prec):
    if prec == 'mix': return f(y.astype(xp.float32)).astype(xp.float64)
    return f(y)

class Atasco(Exception): pass
LIM = [10**9]
def dop853(y, t0, t1, rtol, atol, prec, h=None):
    dt = y.dtype; fv = fmix(y, prec); t = t0; h = h or .01
    K = [None]*(NS+1)
    hs = []
    while t < t1:
        rej = False
        if NFEV[0] > LIM[0]: raise Atasco()
        while True:
            tn = min(t+h, t1); h = tn-t; K[0] = fv
            for s in range(1, NS):
                dy = sum((h*A[s, j])*K[j] for j in range(s) if A[s, j] != 0)
                K[s] = fmix(y+dy.astype(dt), prec)
            yn = y+sum((h*Bv[j])*K[j] for j in range(NS) if Bv[j] != 0).astype(dt)
            K[NS] = fmix(yn, prec)
            sc = atol+xp.maximum(xp.abs(y), xp.abs(yn))*rtol
            e5 = sum(E5[j]*K[j] for j in range(NS+1) if E5[j] != 0)/sc
            e3 = sum(E3[j]*K[j] for j in range(NS+1) if E3[j] != 0)/sc
            s5 = float((e5*e5).sum()); s3 = float((e3*e3).sum())
            en = 0. if s5 == 0 and s3 == 0 else h*s5/np.sqrt((s5+.01*s3)*y.size)
            if en < 1:
                fac = 10. if en == 0 else min(10., .9*en**(-1/8))
                if rej: fac = min(1., fac)
                t = tn; y = yn; fv = K[NS]; hs.append(h); h *= fac; break
            h *= max(.2, .9*en**(-1/8)); rej = True
    return y, hs

def run(Y0, prof, amps, tol, prec, blocks=range(10), y=None, mem=False):
    dt = xp.float32 if prec == 'f32' else xp.float64
    y = xp.asarray(Y0, dt) if y is None else y
    P = xp.asarray(prof, dt); h = None
    for k in blocks:
        y, hs = dop853(y, 10.*k, 10.*k+10, tol, tol*1e-3, prec, h if mem else None)
        if mem and len(hs) > 4: h = float(np.mean(hs[2:4]))
        if k < 9: y = y.copy(); y[:, N:] += xp.asarray(amps[k+1], dt)[:, None]*P
    return y

def err(y, ref): return float(np.sqrt(np.mean(((xp.asnumpy(y) if GPU else np.asarray(y)).astype(np.float64)-ref)**2)))

def px(Y0, prof, amps, tol):
    """Conductor PX: prueba el bloque 0 en cada escalon (del mas barato al mas caro), mide contra una
    referencia interna 1000x mas estricta, elige el escalon que cumple y calibra el colchon."""
    yr = run(Y0, prof, amps, tol*1e-3, 'f64', blocks=[0]); r0 = xp.asnumpy(yr) if GPU else yr
    lim = 2*NFEV[0]   # presupuesto: si un escalon gasta mas del doble que la referencia, esta atascado
    for prec in ('f32', 'mix', 'f64'):
        n0 = NFEV[0]; LIM[0] = n0+lim if prec != 'f64' else 10**9
        try: y0 = run(Y0, prof, amps, tol, prec, blocks=[0]); e = err(y0, r0)
        except Atasco: LIM[0] = 10**9; continue
        if (e <= .5*tol and NFEV[0]-n0 <= lim/2) or prec == 'f64': break
    LIM[0] = 10**9
    cush = float(np.clip(.2*tol/max(e, 1e-300), .3, 20.)) if prec != 'f32' else 1.
    return run(Y0, prof, amps, tol*cush, prec, mem=True), prec, cush

def main():
    sizes = [int(s) for s in os.environ.get('PX_B', '1,64,1024' if GPU else '1,64').split(',')]
    tols = [1e-3, 1e-5, 1e-7, 1e-9, 1e-11]
    out = open('px_gpu_res.csv', 'a'); dev = xp.cuda.runtime.getDeviceProperties(0)['name'].decode() if GPU else 'CPU'
    print('Dispositivo:', dev)
    for B in sizes:
        Y0, prof, amps = make_problem(B)
        fn = f'px_ref_B{B}.npy'
        if os.path.exists(fn): ref = np.load(fn)
        else:
            print(f'B={B}: calculando referencia (f64, tol 1e-13)...', flush=True)
            r = run(Y0, prof, amps, 1e-13, 'f64'); ref = xp.asnumpy(r) if GPU else r; np.save(fn, ref)
        for m in ('f64', 'f32', 'mix'): run(Y0, prof, amps, 1e-3, m, blocks=[0])   # calentar: compilar nucleos de la tarjeta fuera del cronometro
        for tol in tols:
            for modo in ('f64', 'f32', 'mix', 'px'):
                NFEV[0] = 0; sync(); t0 = time.perf_counter()
                LIM[0] = 5*n64 if modo in ('f32', 'mix') else 10**9
                try:
                    if modo == 'px': y, elig, cush = px(Y0, prof, amps, tol)
                    else: y = run(Y0, prof, amps, tol, modo); elig, cush = modo, 1.
                    e = f'{err(y, ref):.3e}'
                except Atasco: elig, cush, e = 'NO_TERMINA', 1., 'nan'
                LIM[0] = 10**9
                sync(); sec = time.perf_counter()-t0
                if modo == 'f64': n64 = NFEV[0]
                linea = f'{dev},{B},{tol:g},{modo},{elig},{cush:.2f},{e},{NFEV[0]},{sec:.4f}'
                print(linea, flush=True); out.write(linea+'\n'); out.flush()

if __name__ == '__main__': main()
