import sys, numpy as np
sys.path.insert(0,'.')
from problemas import PROBLEMAS
from rasgos import rasgos
S=64; X=[]; Cst=[]; grupo=[]
for gi,(nombre,pb) in enumerate(PROBLEMAS.items()):
    Y0=pb['y0'](S); P=pb['params'](S)
    for tol in (1e-4,1e-6,1e-8):
        M=np.load(f'orac_{nombre}_{tol:g}.npy')     # coste de cada umbral, por sistema (datos guardados)
        for s in range(S):
            X.append(rasgos(pb,Y0[s],P[s],tol)); Cst.append(M[:,s]); grupo.append(gi)
np.savez('datos_neuronas.npz',X=np.array(X),C=np.array(Cst),g=np.array(grupo))
print(np.array(X).shape)
