import sys, time, numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'../gpu/pxg')
import pxl, px_general as G
G.MEMO='mem_fe.json'; be=G.CPUC(); S=20000
base=pxl.cargar('feguard_baseline.pxl'); Y0=base['y0'](S); P=base['params'](S)   # LOS MISMOS 20 000 pacientes para todas
res={}
for c in ['baseline','FeTrap-L','E-FPN1-SM','TMPRSS6-partial','FPN1-SM','EG-1']:
    pb=pxl.cargar(f'feguard_{c}.pxl'); log=[]; n=[0]; Y,st,dic=G.px(be,pb,Y0,P,1e-6,log,'fep_'+c,n); res[c]=Y; print(c,dic,flush=True)
B=res['baseline']
print(f'{"candidata":16s} higado (media) | baja frente a sin tratamiento: media [p5-p95] | depositos baja | hierro total (higado+macro+depositos+plasma) baja')
for c in res:
    Y=res[c]; dl=(B[:,2]-Y[:,2])/B[:,2]*100; ds=(B[:,4]-Y[:,4])/B[:,4]*100
    tot=lambda Z: Z[:,1]+Z[:,2]+Z[:,3]+Z[:,4]; dt_=(tot(B)-tot(Y))/tot(B)*100
    print(f'{c:16s} {Y[:,2].mean():6.2f} | {dl.mean():5.1f} % [{np.quantile(dl,.05):5.1f} a {np.quantile(dl,.95):5.1f}] | {ds.mean():5.1f} % | {dt_.mean():5.1f} %')
