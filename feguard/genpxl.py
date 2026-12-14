import sys; sys.path.insert(0,'.')
from lti_feguard_model import CANDIDATES, Params
p=Params()
def pxl(nombre, blk=0., es=0., mult=1.):
    L='max(0, liver)'
    h=f'(hb*hf*(1 + gain*({L}/(Kh + {L})))*{mult})'
    fpn=f'min(1, max(0.01, (1/(1 + sup*{h}))*{1-min(max(es,0),.95)}))'
    gfpn=f'min(1, max(0.05, 1 - cpl*(1 - {fpn})))'
    absf=f'min(1, max(0, bas*{1-blk}*{gfpn}))'
    return f"""# LTI-FeGuard v0.2 (Josh) traducido a PXL SIN CAMBIAR las ecuaciones. Candidata: {nombre}
# Parametros al azar en los MISMOS rangos que sensitivity() de lti_feguard_model.py
problema feguard_{nombre.replace('-','_').lower()}
variables  gut = 2, plasma = 2, liver = 18, macro = 10, stores = 30
parametro  diet entre 0.7 y 1.3
parametro  bas entre 0.10 y 0.28
parametro  hf entre 0.15 y 0.60
parametro  sup entre 1 y 3.5
parametro  lrel entre 0.008 y 0.03
parametro  mrel entre 0.02 y 0.07
parametro  srel entre 0.001 y 0.008
parametro  ploss = {p.passive_loss}
parametro  hb = {p.hepcidin_baseline}
parametro  gain = {p.hepcidin_iron_gain}
parametro  Kh = {p.hepcidin_half_saturation}
parametro  cpl = {p.gut_fpn_coupling}
parametro  pl = {p.plasma_to_liver}
parametro  pm = {p.plasma_to_macrophage}
parametro  ps = {p.plasma_to_stores}
parametro  lcl = {p.liver_clearance}
parametro  scl = {p.store_clearance}
parametro  mcl = {p.macrophage_clearance}
tiempo     de 0 a 365
d gut = diet - diet*{absf} - ploss
d plasma = diet*{absf} + (lrel*liver + mrel*macro + srel*stores)*{fpn} - (pl + pm + ps)*plasma
d liver = pl*plasma - lrel*liver*{fpn} - lcl*liver
d macro = pm*plasma - mrel*macro*{fpn} - mcl*macro
d stores = ps*plasma - srel*stores*{fpn} - scl*stores
"""
open('feguard_baseline.pxl','w').write(pxl('baseline'))
for c in CANDIDATES:
    open(f'feguard_{c.name}.pxl','w').write(pxl(c.name,c.modeled_absorption_block,c.modeled_fpn_suppression,c.modeled_hepcidin_multiplier))
