"""Variante 'en el momento': al arrancar, la PX corre una MUESTRA del propio problema con cada umbral seguro,
entrena la neurona con esos datos (+ los datos guardados de otros problemas) y la aplica al resto de sistemas.
Opciones seguras solamente: umbral 1.5, 2, 3, 4 (nunca 'no cambiar de motor')."""
import numpy as np
from neurona import init, fwd, adam, X, C, g, NOM
SEG=[0,1,2,3]; Cs=C[:,SEG]; L=np.log(Cs); L=L-L[:,2:3]
def corre(con_otros, motor_entreno=None, nmu=16, semillas=5):
    R={'fijo3':0,'mejor_fijo_muestra':0,'neurona':0,'oraculo':0,'coste_muestra':0}; n=0
    for p in range(4):
        for k in range(3):                       # 3 tolerancias, 64 sistemas cada una
            idx=np.where(g==p)[0][k*64:(k+1)*64]
            for sem in range(semillas):
                r=np.random.default_rng(sem); mu_=r.choice(64,nmu,replace=False); resto=np.setdiff1d(np.arange(64),mu_)
                tr=idx[mu_]; te=idx[resto]
                if con_otros: tr=np.r_[tr, np.where(g!=p)[0]]
                m,s=X[tr].mean(0),X[tr].std(0)+1e-9
                W=init(np.random.default_rng(sem),5,8,4); W=adam(W,(X[tr]-m)/s,L[tr],it=3000) if motor_entreno is None else motor_entreno(W,(X[tr]-m)/s,L[tr])
                o,_=fwd(W,(X[te]-m)/s); el=o.argmin(1)
                bf=np.argmin(Cs[idx[mu_]].sum(0))
                R['fijo3']+=Cs[te,2].sum(); R['neurona']+=Cs[te,el].sum(); R['oraculo']+=Cs[te].min(1).sum(); R['mejor_fijo_muestra']+=Cs[te,bf].sum()
                R['coste_muestra']+=Cs[idx[mu_]].sum()    # lo que cuesta correr la muestra con los 4 umbrales
                n+=len(te)
    return {k:round(v/n,1) for k,v in R.items()}
if __name__=='__main__':
    print('solo muestra del propio problema:', corre(False))
    print('muestra + datos guardados de otros problemas:', corre(True))
