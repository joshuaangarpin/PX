"""PX COMO MOTOR PARA ENTRENAR NEURONAS.
Entrenar = bajar por la superficie de error (la 'bola que rueda' del video). En matematicas eso es una ecuacion:
    d(pesos)/dt = -gradiente(error)          (flujo del gradiente)
y se puede resolver con los motores de la PX:
  - PX-explicito: DOP853 adaptativo (el mismo motor de las cadenas), paso controlado por tolerancia
  - PX-implicito: Euler linealmente implicito (como EXT3/ROS: usa la 'rigidez' = Hessiana), paso que crece solo
  - PX (cambio de motor): empieza explicito y pasa al implicito cuando detecta rigidez (h*lambda), como en las ecuaciones
Se compara contra lo que usa todo el mundo: descenso de gradiente (GD) y Adam, con su mejor tasa de aprendizaje.
Se cuenta TODO en 'evaluaciones de gradiente' (una Hessiana = n evaluaciones). Entrenamiento con todos los datos a la vez."""
import numpy as np, sys, time
from scipy.integrate._ivp import dop853_coefficients as DC

# ---------------- tareas
def tarea(nombre, seed=0):
    r = np.random.default_rng(seed)
    if nombre == 'regresion':
        x = np.linspace(-1, 1, 256)[:, None]; y = np.sin(3*x)+.3*np.cos(7*x); capas = [1, 32, 1]; tipo = 'mse'
    else:  # dos lunas
        n = 256; t = np.pi*r.random(n); a = np.c_[np.cos(t), np.sin(t)]; b = np.c_[1-np.cos(t), .5-np.sin(t)]
        x = np.r_[a, b]+.1*r.normal(size=(2*n, 2)); y = np.r_[np.zeros(n), np.ones(n)][:, None]; capas = [2, 16, 16, 1]; tipo = 'log'
    forma = [(capas[i], capas[i+1]) for i in range(len(capas)-1)]
    th0 = np.concatenate([np.r_[r.normal(0, 1/np.sqrt(a), a*b), np.zeros(b)] for a, b in forma])
    return x, y, forma, tipo, th0

def red(th, forma, x):
    hs = [x]; k = 0
    for i, (a, b) in enumerate(forma):
        W = th[k:k+a*b].reshape(a, b); k += a*b; c = th[k:k+b]; k += b
        z = hs[-1]@W+c; hs.append(np.tanh(z) if i < len(forma)-1 else z)
    return hs

def perdida_grad(th, T):
    x, y, forma, tipo, _ = T; hs = red(th, forma, x); o = hs[-1]; n = len(x)
    if tipo == 'mse': L = .5*np.mean((o-y)**2); d = (o-y)/n
    else: p = 1/(1+np.exp(-o)); L = -np.mean(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12)); d = (p-y)/n
    g = []; k = len(th)
    for i in range(len(forma)-1, -1, -1):
        a, b = forma[i]; W = th[sum(p*q+q for p, q in forma[:i]):][:a*b].reshape(a, b)
        gW = hs[i].T@d; gc = d.sum(0); g = [gW.ravel(), gc]+g
        if i > 0: d = (d@W.T)*(1-hs[i]**2)
    return L, np.concatenate(g)

class Cuenta:
    def __init__(s, T, presu): s.T = T; s.n = 0; s.presu = presu; s.hist = []; s.mejor = np.inf
    def __call__(s, th, registra=False):
        s.n += 1; L, g = perdida_grad(th, s.T)
        if registra: s.anota(L)
        return L, g
    def anota(s, L):    # solo cuenta el error de los pesos ACEPTADOS (no los de prueba), para comparar justo
        if L == L: s.mejor = min(s.mejor, L)
        s.hist.append((s.n, s.mejor))

# ---------------- optimizadores clasicos
def gd(T, th, lr, presu):
    f = Cuenta(T, presu)
    while f.n < presu: L, g = f(th, True); th = th-lr*g
    return f
def adam(T, th, lr, presu):
    f = Cuenta(T, presu); m = 0*th; v = 0*th; k = 0
    while f.n < presu:
        k += 1; L, g = f(th, True); m = .9*m+.1*g; v = .999*v+.001*g*g; th = th-lr*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
    return f

# ---------------- motores PX sobre el flujo del gradiente
A = DC.A[:12, :12]; Bc = DC.B; E5 = DC.E5; E3 = DC.E3
def hess(f, th, g0):
    n = len(th); H = np.zeros((n, n))
    for j in range(n):
        d = 1e-6*max(1, abs(th[j])); t2 = th.copy(); t2[j] += d; H[:, j] = (f(t2)[1]-g0)/d
    return .5*(H+H.T)
def px_flujo(T, th, rtol, presu, modo='px', umbral=3.0):
    """modo: 'explicito' (solo DOP853), 'implicito' (solo Euler lin. implicito), 'px' (cambia solo, como la PX)"""
    f = Cuenta(T, presu); atol = rtol*1e-3; L, g = f(th, True); K = np.zeros((13, len(th))); K[0] = -g
    h = 1e-3; metodo = 0 if modo != 'implicito' else 1; rig = 0; nosti = 0; H = None; edadH = 99
    while f.n < presu:
        if metodo == 0:
            for s in range(1, 12): K[s] = -f(th+h*(A[s, :s]@K[:s]))[1]
            yn = th+h*(Bc@K[:12]); Ln, gn = f(yn); K[12] = -gn
            sc = atol+np.maximum(abs(th), abs(yn))*rtol; e5 = (E5@K)/sc; e3 = (E3@K)/sc
            s5, s3 = (e5**2).sum(), (e3**2).sum(); en = 0 if s5 == 0 else h*s5/np.sqrt((s5+.01*s3)*len(th))
            if en < 1:
                num = ((K[12]-K[11])**2).sum(); den = ((yn-(th+h*(A[11, :11]@K[:11])))**2).sum()
                hl = h*np.sqrt(num/den) if den > 0 else 0
                th = yn; f.anota(Ln); K[0] = K[12]; h *= min(10, .9*en**(-1/8)) if en > 0 else 10
                if hl > umbral: rig += 1; nosti = 0
                else:
                    nosti += 1
                    if nosti >= 6: rig = 0
                if modo == 'px' and rig >= 3: metodo = 1; H = None
            else: h *= max(.2, .9*en**(-1/8))
        else:   # Euler linealmente implicito con extrapolacion 1-2 (estimador de error) y Hessiana reutilizada
            if H is None or edadH > 10:
                L, g = f(th); H = hess(lambda t: f(t), th, g); f.n += 0; edadH = 0
            g0 = -K[0]
            M1 = np.eye(len(th))+h*H; y1 = th-np.linalg.solve(M1, h*g0)
            M2 = np.eye(len(th))+.5*h*H; ym = th-np.linalg.solve(M2, .5*h*g0); gm = f(ym)[1]; y2 = ym-np.linalg.solve(M2, .5*h*gm)
            yn = 2*y2-y1; sc = atol+np.maximum(abs(th), abs(yn))*rtol; en = np.sqrt(np.mean(((yn-y2)/sc)**2))
            if en <= 1:
                Ln, gn = f(yn); th = yn; f.anota(Ln); K[0] = -gn; edadH += 1; h *= min(5, .9*en**(-.5)) if en > 0 else 5
            else: h *= max(.2, .9*en**(-.5))
    return f

def mejor_de(fn, args_list, T, th0, presu):
    res = [(fn(T, th0.copy(), a, presu), a) for a in args_list]
    return min(res, key=lambda r: r[0].mejor)

def perdida_en(f, n):
    best = np.inf
    for k, L in f.hist:
        if k > n: break
        best = L
    return best

if __name__ == '__main__':
    presu = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    for nombre in ('regresion', 'lunas'):
        for seed in (0, 1, 2):
            T = tarea(nombre, seed); th0 = T[4]
            fgd, lgd = mejor_de(gd, [.03, .1, .3, 1, 3], T, th0, presu)
            fad, lad = mejor_de(adam, [1e-3, 3e-3, 1e-2, 3e-2, .1], T, th0, presu)
            fex, rex = mejor_de(lambda T, th, r, p: px_flujo(T, th, r, p, 'explicito'), [1e-1, 1e-2, 1e-3], T, th0, presu)
            fim, rim = mejor_de(lambda T, th, r, p: px_flujo(T, th, r, p, 'implicito'), [1e-1, 1e-2, 1e-3], T, th0, presu)
            fpx, rpx = mejor_de(lambda T, th, r, p: px_flujo(T, th, r, p, 'px'), [1e-1, 1e-2, 1e-3], T, th0, presu)
            fila = f'{nombre:9s} semilla {seed} n_pesos={len(th0)} | error tras ' + ', '.join(str(b) for b in (500, 2000, presu)) + ' gradientes:'
            print(fila, flush=True)
            for et, f, a in (('GD', fgd, lgd), ('Adam', fad, lad), ('PX-explicito', fex, rex), ('PX-implicito', fim, rim), ('PX (cambia solo)', fpx, rpx)):
                print(f'   {et:17s} (ajuste {a:g}): ' + '  '.join(f'{perdida_en(f, b):.2e}' for b in (500, 2000, presu)), flush=True)
