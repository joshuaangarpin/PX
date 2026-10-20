"""NEURONAS DENTRO DE LA PX: red pequena (5 entradas -> 8 neuronas -> 6 salidas) que predice el coste (log) de cada umbral
de rigidez para un sistema, a partir de rasgos medidos al arrancar. La PX elige el umbral de menor coste predicho.
Prueba honesta: se entrena SIN un problema y se mide en ese problema (nunca visto)."""
import numpy as np, sys
D=np.load('datos_neuronas.npz'); X,C,g=D['X'],D['C'],D['g']
HLS=['1.5','2.0','3.0','4.0','6.1','1e9']; NOM=['lorenz','vanderpol','robertson','prothero']
L=np.log(np.minimum(C,1e7)); L=L-L[:,2:3]          # coste relativo al umbral fijo 3.0 (log)
def init(r,ni,nh,no): return [r.normal(0,1/np.sqrt(ni),(ni,nh)),np.zeros(nh),r.normal(0,1/np.sqrt(nh),(nh,no)),np.zeros(no)]
def fwd(W,x): h=np.tanh(x@W[0]+W[1]); return h@W[2]+W[3], h
def grad(W,x,y):
    o,h=fwd(W,x); e=(o-y)/len(x); gW2=h.T@e; gb2=e.sum(0); dh=(e@W[2].T)*(1-h*h); return [x.T@dh, dh.sum(0), gW2, gb2], float(np.mean((o-y)**2))
def adam(W,x,y,it=4000,lr=.01,l2=1e-3):
    m=[0*w for w in W]; v=[0*w for w in W]
    for k in range(1,it+1):
        G,_=grad(W,x,y); G=[gg+l2*w for gg,w in zip(G,W)]
        for i in range(4): m[i]=.9*m[i]+.1*G[i]; v[i]=.999*v[i]+.001*G[i]**2; W[i]-=lr*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
    return W
def entrenar(x,y,seed=0,motor='adam'):
    W=init(np.random.default_rng(seed),x.shape[1],8,y.shape[1]); return adam(W,x,y) if motor=='adam' else MOTORES[motor](W,x,y)
MOTORES={}
def evaluar(motor='adam'):
    tot={'fijo3':0,'neurona':0,'oraculo':0,'mejor_fijo_entreno':0}; filas=[]
    for out in range(4):
        tr=g!=out; te=g==out
        mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9; xs=(X-mu)/sd
        W=entrenar(xs[tr],L[tr],0,motor); o,_=fwd(W,xs[te]); el=o.argmin(1)
        c3=C[te][:,2].sum(); cn=C[te][np.arange(te.sum()),el].sum(); co=C[te].min(1).sum()
        bf=np.argmin(C[tr].sum(0)); cb=C[te][:,bf].sum()
        tot['fijo3']+=c3; tot['neurona']+=cn; tot['oraculo']+=co; tot['mejor_fijo_entreno']+=cb
        filas.append(f"{NOM[out]:10s} (no visto): fijo 3.0={c3/te.sum():7.0f}  neurona={cn/te.sum():7.0f} ({100*(cn/c3-1):+.1f}%)  mejor fijo del entreno ({HLS[bf]})={cb/te.sum():7.0f}  oraculo={co/te.sum():7.0f}")
    return filas, tot
if __name__=='__main__':
    f,t=evaluar(); print('\n'.join(f)); print({k:round(v/len(X)) for k,v in t.items()})
