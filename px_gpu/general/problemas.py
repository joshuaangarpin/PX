"""PROBLEMAS para la PX general. Cada problema se describe con:
  NV   numero de variables,  NP numero de parametros por sistema
  RHS  el cuerpo en C de la ecuacion: dy[i] = ... usando y[], p[], t (cualquier ecuacion, escrita por el usuario)
  y0(S), params(S): condiciones iniciales y parametros de S sistemas (un 'ensemble')
  T0, T1: intervalo de tiempo
  RHS_PY: la misma ecuacion en Python (solo para calcular la referencia con SciPy)
Para agregar tu propia ecuacion basta copiar un bloque y cambiar estas lineas."""
import numpy as np

PROBLEMAS = {}

# 1) LORENZ: no rigido, caotico. Parametro rho entre 20 y 30.
PROBLEMAS['lorenz'] = dict(
    NV=3, NP=1, T0=0., T1=5.,
    RHS="""
    dy[0] = (T)10*(y[1]-y[0]);
    dy[1] = y[0]*(p[0]-y[2]) - y[1];
    dy[2] = y[0]*y[1] - (T)(8.0/3.0)*y[2];
    """,
    RHS_PY=lambda t, y, p: [10*(y[1]-y[0]), y[0]*(p[0]-y[2])-y[1], y[0]*y[1]-8/3*y[2]],
    y0=lambda S: np.tile([1., 1., 1.], (S, 1)),
    params=lambda S: (20+10*np.random.default_rng(1).random(S))[:, None])

# 2) VAN DER POL: rigidez MEZCLADA. mu entre 1 (suave) y 1000 (muy rigido), repartido en escala logaritmica.
PROBLEMAS['vanderpol'] = dict(
    NV=2, NP=1, T0=0., T1=6.,
    RHS="""
    dy[0] = y[1];
    dy[1] = p[0]*(((T)1-y[0]*y[0])*y[1]) - y[0];
    """,
    RHS_PY=lambda t, y, p: [y[1], p[0]*((1-y[0]**2)*y[1])-y[0]],
    y0=lambda S: np.tile([2., 0.], (S, 1)),
    params=lambda S: (10**(3*np.random.default_rng(2).random(S)))[:, None])

# 3) ROBERTSON: quimica, MUY rigido (clasico de prueba). Se varia k1 entre 0.02 y 0.08.
PROBLEMAS['robertson'] = dict(
    NV=3, NP=1, T0=0., T1=40.,
    RHS="""
    dy[0] = -p[0]*y[0] + (T)1e4*y[1]*y[2];
    dy[1] =  p[0]*y[0] - (T)1e4*y[1]*y[2] - (T)3e7*y[1]*y[1];
    dy[2] = (T)3e7*y[1]*y[1];
    """,
    RHS_PY=lambda t, y, p: [-p[0]*y[0]+1e4*y[1]*y[2], p[0]*y[0]-1e4*y[1]*y[2]-3e7*y[1]**2, 3e7*y[1]**2],
    y0=lambda S: np.tile([1., 0., 0.], (S, 1)),
    params=lambda S: (0.02+0.06*np.random.default_rng(3).random(S))[:, None])

# 4) PROTHERO-ROBINSON: rigido Y DEPENDIENTE DEL TIEMPO, con SOLUCION EXACTA y(t) = sin(t) (si y0 = 0).
#    y' = lam*(y - sin t) + cos t, lam entre -1e2 y -1e5. Prueba que los implicitos tratan bien el tiempo.
PROBLEMAS['prothero'] = dict(
    NV=1, NP=1, T0=0., T1=10., DEPENDE_T=True,
    RHS="""
    dy[0] = p[0]*(y[0]-sin(t)) + cos(t);
    """,
    RHS_PY=lambda t, y, p: [p[0]*(y[0]-np.sin(t))+np.cos(t)],
    EXACTA=lambda t: np.array([np.sin(t)]),
    y0=lambda S: np.zeros((S, 1)),
    params=lambda S: (-10**(2+3*np.random.default_rng(4).random(S)))[:, None])
