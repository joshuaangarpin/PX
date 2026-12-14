#!/usr/bin/env python3
"""LTI-FeGuard v0.2 — exploratory research model, not clinically validated."""
from dataclasses import dataclass, asdict
import argparse, csv, json, math, random
from pathlib import Path
VERSION='0.2.0'
DISCLAIMER='Prototype only: parameters are illustrative and not calibrated to experimental or patient data. Not for diagnosis, dosing, or treatment decisions.'
@dataclass
class Params:
    dietary_iron:float=1.0; passive_loss:float=0.12; basal_absorption_fraction:float=0.18
    hepcidin_baseline:float=0.45; hfe_hepcidin_factor:float=0.35; hepcidin_iron_gain:float=0.7
    hepcidin_half_saturation:float=8.0; hepcidin_fpn_suppression:float=2.2; gut_fpn_coupling:float=0.65
    plasma_to_liver:float=0.06; plasma_to_macrophage:float=0.05; plasma_to_stores:float=0.025
    liver_release:float=0.018; macrophage_release:float=0.045; stores_release:float=0.004
    liver_clearance:float=0.001; store_clearance:float=0.0005; macrophage_clearance:float=0.0005
    dt_days:float=0.25
@dataclass
class Candidate:
    name:str; mechanism:str; base_score:float; score_sd:float
    modeled_absorption_block:float=0.0; modeled_fpn_suppression:float=0.0; modeled_hepcidin_multiplier:float=1.0
CANDIDATES=[
 Candidate('FeTrap-L','Hypothetical non-absorbed luminal iron binder',60.8,13,modeled_absorption_block=.45),
 Candidate('E-FPN1-SM','Hypothetical enterocyte-localized RNF217/FPN regulation',56.4,16,modeled_fpn_suppression=.35),
 Candidate('TMPRSS6-partial','Hypothetical partial TMPRSS6 modulation',54.0,18,modeled_hepcidin_multiplier=1.30),
 Candidate('FPN1-SM','Hypothetical direct/systemic ferroportin modulation',47.6,20,modeled_fpn_suppression=.25),
 Candidate('EG-1','Hypothetical intestinal DMT1 inhibition',44.4,20,modeled_absorption_block=.25)]
def clamp(x,a,b): return max(a,min(b,x))
def hepcidin_signal(liver,p,multiplier=1):
    sig=max(liver,0)/(p.hepcidin_half_saturation+max(liver,0))
    return max(0,p.hepcidin_baseline*p.hfe_hepcidin_factor*(1+p.hepcidin_iron_gain*sig)*multiplier)
def fpn_fraction(hepcidin,p,extra_suppression=0):
    return clamp((1/(1+p.hepcidin_fpn_suppression*hepcidin))*(1-clamp(extra_suppression,0,.95)),.01,1)
def simulate(days=365,params=None,candidate=None,initial=None):
    p=params or Params(); c=candidate or Candidate('baseline','no intervention',0,0)
    s={'gut':2.,'plasma':2.,'liver':18.,'macrophages':10.,'stores':30.}; s.update(initial or {})
    dt=p.dt_days; n=max(1,int(days/dt)); trace=[]
    for step in range(n+1):
        t=step*dt; h=hepcidin_signal(s['liver'],p,c.modeled_hepcidin_multiplier); fpn=fpn_fraction(h,p,c.modeled_fpn_suppression)
        gut_fpn=clamp(1-p.gut_fpn_coupling*(1-fpn),.05,1)
        abs_frac=clamp(p.basal_absorption_fraction*(1-c.modeled_absorption_block)*gut_fpn,0,1)
        intake=p.dietary_iron; absorbed=intake*abs_frac
        lout=p.liver_release*s['liver']*fpn; mout=p.macrophage_release*s['macrophages']*fpn; sout=p.stores_release*s['stores']*fpn
        pl=s['plasma']; lcap=p.plasma_to_liver*pl; mcap=p.plasma_to_macrophage*pl; scap=p.plasma_to_stores*pl
        d={'gut':intake-absorbed-p.passive_loss,'plasma':absorbed+lout+mout+sout-lcap-mcap-scap,
           'liver':lcap-lout-p.liver_clearance*s['liver'],'macrophages':mcap-mout-p.macrophage_clearance*s['macrophages'],
           'stores':scap-sout-p.store_clearance*s['stores']}
        if step%max(1,int(30/dt))==0 or step==n:
            trace.append({'day':round(t,3),**{k:round(v,5) for k,v in s.items()},'hepcidin':round(h,6),'ferroportin_fraction':round(fpn,6),'absorption_fraction':round(abs_frac,6),'absorbed_iron':round(absorbed,6)})
        if step<n:
            for k in s: s[k]=max(0,s[k]+dt*d[k])
    return {'candidate':c.name,'days':days,'parameters':asdict(p),'candidate_assumptions':asdict(c),'final':{k:round(v,6) for k,v in s.items()},'final_hepcidin':round(hepcidin_signal(s['liver'],p,c.modeled_hepcidin_multiplier),6),'trace':trace,'disclaimer':DISCLAIMER}
def ranking_stability(n=2000,seed=20261020):
    rng=random.Random(seed); wins={c.name:0 for c in CANDIDATES}; vals={c.name:[] for c in CANDIDATES}
    for _ in range(n):
        draw=[]
        for c in CANDIDATES:
            v=clamp(rng.gauss(c.base_score,c.score_sd),0,100); draw.append((v,c.name)); vals[c.name].append(v)
        wins[max(draw)[1]]+=1
    return {'n_simulations':n,'seed':seed,'interpretation':'Robustness of provisional analyst scores only; not efficacy probabilities.','results':[{'candidate':c.name,'base_score_v0_1':c.base_score,'assumed_score_sd':c.score_sd,'mean_sampled_score':round(sum(vals[c.name])/n,2),'rank_1_frequency_pct':round(100*wins[c.name]/n,2)} for c in CANDIDATES]}
def sensitivity(n=500,seed=77):
    rng=random.Random(seed); rows=[]
    for c in CANDIDATES:
        liver=[]; stores=[]
        for _ in range(n):
            p=Params(dietary_iron=rng.uniform(.7,1.3),basal_absorption_fraction=rng.uniform(.10,.28),hfe_hepcidin_factor=rng.uniform(.15,.60),hepcidin_fpn_suppression=rng.uniform(1,3.5),liver_release=rng.uniform(.008,.03),macrophage_release=rng.uniform(.02,.07),stores_release=rng.uniform(.001,.008))
            r=simulate(365,p,c); liver.append(r['final']['liver']); stores.append(r['final']['stores'])
        def stats(a):
            a=sorted(a); return round(sum(a)/len(a),3),round(a[int(.05*len(a))],3),round(a[min(len(a)-1,int(.95*len(a)))],3)
        lm,lp5,lp95=stats(liver); sm,sp5,sp95=stats(stores)
        rows.append({'candidate':c.name,'liver_mean':lm,'liver_p05':lp5,'liver_p95':lp95,'stores_mean':sm,'stores_p05':sp5,'stores_p95':sp95})
    return {'n_parameter_draws_per_candidate':n,'seed':seed,'parameter_ranges':'Exploratory uniform ranges coded in source; not empirical confidence intervals.','results':rows,'disclaimer':DISCLAIMER}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--days',type=float,default=365); ap.add_argument('--candidate',default='baseline',choices=['baseline']+[c.name for c in CANDIDATES]); ap.add_argument('--ranking-stability',action='store_true'); ap.add_argument('--sensitivity',action='store_true'); ap.add_argument('--json',type=Path); ap.add_argument('--csv',type=Path); ap.add_argument('--show-evidence',action='store_true'); a=ap.parse_args()
    if a.show_evidence: print(Path(__file__).with_name('evidence_ledger.json').read_text(encoding='utf8')); return
    c=next((x for x in CANDIDATES if x.name==a.candidate),Candidate('baseline','no intervention',0,0))
    out=ranking_stability() if a.ranking_stability else sensitivity() if a.sensitivity else simulate(a.days,candidate=c)
    payload=json.dumps(out,indent=2,ensure_ascii=False); print(payload)
    if a.json: a.json.write_text(payload,encoding='utf8')
    if a.csv and 'results' in out:
        with a.csv.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(out['results'][0])); w.writeheader(); w.writerows(out['results'])
if __name__=='__main__': main()
