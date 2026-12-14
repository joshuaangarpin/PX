import sys, time, numpy as np, dataclasses
sys.path.insert(0,'.'); sys.path.insert(0,'../gpu/pxg')
import lti_feguard_model as F, pxl, px_general as G
from scipy.integrate import solve_ivp
rng=np.random.default_rng(1)
cands=[F.Candidate('baseline','',0,0)]+F.CANDIDATES
def josh_d(s,p,c):
    h=F.hepcidin_signal(s[2],p,c.modeled_hepcidin_multiplier); fpn=F.fpn_fraction(h,p,c.modeled_fpn_suppression)
    gf=F.clamp(1-p.gut_fpn_coupling*(1-fpn),.05,1); af=F.clamp(p.basal_absorption_fraction*(1-c.modeled_absorption_block)*gf,0,1)
    a=p.dietary_iron*af; lo=p.liver_release*s[2]*fpn; mo=p.macrophage_release*s[3]*fpn; so=p.stores_release*s[4]*fpn; pl=s[1]
    return np.array([p.dietary_iron-a-p.passive_loss, a+lo+mo+so-(p.plasma_to_liver+p.plasma_to_macrophage+p.plasma_to_stores)*pl,
        p.plasma_to_liver*pl-lo-p.liver_clearance*s[2], p.plasma_to_macrophage*pl-mo-p.macrophage_clearance*s[3], p.plasma_to_stores*pl-so-p.store_clearance*s[4]])
peor=0
for c in cands:
    pb=pxl.cargar(f'feguard_{c.name}.pxl'); P=pb['params'](50)
    for k in range(50):
        q=P[k]; p=F.Params(dietary_iron=q[0],basal_absorption_fraction=q[1],hfe_hepcidin_factor=q[2],hepcidin_fpn_suppression=q[3],liver_release=q[4],macrophage_release=q[5],stores_release=q[6])
        s=rng.uniform(0,60,5); a=josh_d(s,p,c); b=np.array(pb['RHS_PY'](0,s,q)); peor=max(peor,np.abs(a-b).max()/(np.abs(a).max()+1e-30))
print('1) ecuaciones PXL vs las de Josh, diferencia relativa maxima:', peor)
# 2) Euler dt=0.25 vs exacto, parametros por defecto
for c in cands:
    r=F.simulate(365,F.Params(),c)['final']; p=F.Params()
    ex=solve_ivp(lambda t,s: josh_d(s,p,c),(0,365),[2,2,18,10,30],method='DOP853',rtol=1e-12,atol=1e-12).y[:,-1]
    e=[abs(r[k]-ex[i])/abs(ex[i]) for i,k in enumerate(['gut','plasma','liver','macrophages','stores'])]
    print(f'2) {c.name:16s} Euler dt=0.25: error higado {e[2]:.1e}  depositos {e[4]:.1e}  peor {max(e):.1e} | higado exacto {ex[2]:.4f} Euler {r["liver"]:.4f}')
