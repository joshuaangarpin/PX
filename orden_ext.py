"""Euler linealmente implicito + extrapolacion (familia LIMEX/SEULEX de Deuflhard). Secuencia 1,2,3 -> orden 3.
Sin coeficientes que se puedan copiar mal: solo la regla de Aitken-Neville. Se verifica el orden numericamente."""
import numpy as np
from scipy.integrate import solve_ivp
def paso(f, Jf, y, h, seq=(1, 2, 3)):
    J = Jf(y); f0 = f(y); T = []
    for n in seq:
        hs = h/n; W = np.eye(len(y))-hs*J; z = y.copy(); fz = f0
        for k in range(n):
            z = z+np.linalg.solve(W, hs*fz)
            if k < n-1: fz = f(z)
        T.append([z])
    for j in range(1, len(seq)):
        for k in range(1, j+1):
            T[j].append(T[j][k-1]+(T[j][k-1]-T[j-1][k-1])/(seq[j]/seq[j-k]-1))
    return T[-1][-1], T[-1][-2]
if __name__ == '__main__':
    mu = 5.; f = lambda y: np.array([y[1], mu*(1-y[0]**2)*y[1]-y[0]]); Jf = lambda y: np.array([[0, 1], [-2*mu*y[0]*y[1]-1, mu*(1-y[0]**2)]])
    y0 = np.array([2., 0.])
    for h in (.02, .01, .005, .0025):
        y1, yh = paso(f, Jf, y0, h); ex = solve_ivp(lambda t, y: f(y), (0, h), y0, method='Radau', rtol=1e-14, atol=1e-16).y[:, -1]
        print(h, 'error local real %.2e' % np.abs(y1-ex).max(), ' estimador %.2e' % np.abs(y1-yh).max())
    ref = solve_ivp(lambda t, y: f(y), (0, 1), y0, method='Radau', rtol=1e-13, atol=1e-14).y[:, -1]; ep = None
    for n in (50, 100, 200, 400):
        y = y0.copy()
        for _ in range(n): y, _ = paso(f, Jf, y, 1/n)
        e = np.abs(y-ref).max(); print(f'global n={n}: {e:.2e}'+(f'  orden {np.log2(ep/e):.2f}' if ep else '')); ep = e
