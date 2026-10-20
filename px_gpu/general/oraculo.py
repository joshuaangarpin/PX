import sys, os, numpy as np
sys.path.insert(0,'.')
import px_general as G
from problemas import PROBLEMAS
be=G.CPUC(); S=64; HLS=['1.5','2.0','3.0','4.0','6.1','1e9']
res={}
for nombre,pb in PROBLEMAS.items():
    Y0=pb['y0'](S); P=pb['params'](S)
    for tol in (1e-4,1e-6,1e-8):
        M=[]
        for hl in HLS:
            os.environ['PXG_HL']=hl
            Y,st=be.resolver(pb,np.float64,Y0,P,pb['T0'],pb['T1'],tol,None,1,300000)
            c=st[:,0].astype(float); c[st[:,2]<0]=1e9; M.append(c)
        M=np.array(M); base=M[2].sum(); orac=M.min(0).sum()
        print(f"{nombre:10s} {tol:g}: HL=3 {base/S:8.0f}  oraculo {orac/S:8.0f}  ({100*(1-orac/base):4.1f}% posible)  mejores: "+' '.join(f"{h}:{(M.argmin(0)==i).sum()}" for i,h in enumerate(HLS)),flush=True)
        np.save(f'orac_{nombre}_{tol:g}.npy',M)
