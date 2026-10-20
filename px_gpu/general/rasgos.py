"""rasgos baratos que la PX puede medir al arrancar cada sistema (sin saber de que problema se trata)"""
import numpy as np
def jac(f, y, p, t=0.0):
    n=len(y); J=np.zeros((n,n)); f0=np.array(f(t,y,p),float)
    for j in range(n):
        d=1e-7*max(abs(y[j]),1e-5); yy=np.array(y,float); yy[j]+=d; J[:,j]=(np.array(f(t,yy,p))-f0)/d
    return J, f0
def rasgos(pb, y0, p, tol):
    """1) log tol  2) rigidez inicial rho(J)*T  3) rigidez a lo largo de un recorrido grueso (5 puntos, Euler explicito muy corto)
       4) cuanto cambia la rigidez (max/min)  5) escala de la derivada |f|/|y|*T"""
    T=pb['T1']-pb['T0']; f=pb['RHS_PY']; y=np.array(y0,float); t=pb['T0']; rhos=[]
    J,f0=jac(f,y,p,t); rhos.append(max(abs(np.linalg.eigvals(J))))
    esc=np.linalg.norm(f0)/(np.linalg.norm(y)+1e-6)
    for k in range(4):           # sondeo: 4 pasos implicitos de Euler grandes (estables) para ver la rigidez mas adelante
        h=T/40; J,fk=jac(f,y,p,t)
        try: y=y+np.linalg.solve(np.eye(len(y))-h*J, h*fk)
        except Exception: pass
        t+=h; J2,_=jac(f,y,p,t); rhos.append(max(abs(np.linalg.eigvals(J2))))
    r=np.array(rhos)*T
    return [np.log10(tol), np.log10(1+r[0]), np.log10(1+r.max()), np.log10(1+r.max())-np.log10(1+r.min()), np.log10(1+esc*T)]
