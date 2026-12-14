import sys, time, numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'../gpu/pxg')
import lti_feguard_model as F, pxl, px_general as G
G.MEMO='mem_fe.json'
t0=time.time(); J=F.sensitivity(); tj=time.time()-t0
print(f'Josh sensitivity(): 500 pacientes x 5 candidatas, Euler, {tj:.1f} s')
be=G.CPUC(); S=int(sys.argv[1])
for row in J['results']:
    c=row['candidate']; pb=pxl.cargar(f'feguard_{c}.pxl'); Y0=pb['y0'](S); P=pb['params'](S)
    log=[]; n=[0]; t0=time.time(); Y,st,dic=G.px(be,pb,Y0,P,1e-6,log,'fe_'+c,n); t=time.time()-t0
    L=Y[:,2]; Sx=Y[:,4]; q=lambda a:(a.mean(),np.quantile(a,.05),np.quantile(a,.95))
    print(f'{c:16s} Josh(500): higado {row["liver_mean"]:.2f} [{row["liver_p05"]:.2f}-{row["liver_p95"]:.2f}]  |  PX({S}): higado {q(L)[0]:.2f} [{q(L)[1]:.2f}-{q(L)[2]:.2f}] depositos {q(Sx)[0]:.2f}  {t:.2f}s {dic}', flush=True)
