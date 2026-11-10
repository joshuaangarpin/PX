"""PIEZAS v2 (8 nov 2026): todo lo de piezas.py (sin cambiarlo) + la PALABRA COMPLETA:
las 28 capas (Q,K,V -> atencion -> salida -> MLP) + capa final, una detras de otra, para medir lo que de verdad cuesta una palabra.
Ajuste nuevo: 'grafo' = 0 lanza cada nucleo por separado (~170 arranques por palabra); 1 graba toda la palabra como un
grafo CUDA y la lanza de un solo golpe (quita el costo de arrancar nucleos, la idea de la PX: todo dentro de la tarjeta)."""
import numpy as np, cupy as cp
import piezas as P
from piezas import _modulo, MLP_SRC, GEMV_SRC, H, I, EPS, NQ, NKV, D, GQ

def lanzador(pz, cfg):
    """devuelve correr(i) para una pieza ya creada y una configuracion (los mismos nucleos que piezas.py)."""
    if isinstance(pz, P.PiezaMLP):
        kn, k1, k2 = _modulo(MLP_SRC, cfg, ('norma', 'k1q', 'k2q')); tpr, blk, na = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['norma_aparte']
        def correr(i):
            Qg, Sg, Qu, Su, Qd, Sd = pz.copias[i % pz.n]
            if na: kn((1,), (256,), (pz.x, pz.gam, pz.xng, np.int32(H), np.float32(EPS)))
            k1(((I*tpr + blk - 1)//blk,), (blk,), (pz.x, pz.gam, pz.xng, Qg, Sg, Qu, Su, pz.h, np.int32(H), np.int32(I), np.float32(EPS), np.int32(na)), shared_mem=H*4)
            k2(((H*tpr + blk - 1)//blk,), (blk,), (Qd, Sd, pz.h, pz.x, pz.y, np.int32(H), np.int32(I)))
        return correr
    if isinstance(pz, P.PiezaGemv):
        (k,) = _modulo(GEMV_SRC, cfg, ('gemv4',)); tpr, blk = cfg['hilos_fila'], cfg['hilos_grupo']
        def correr(i):
            Q, S = pz.copias[i % pz.n]
            k(((pz.R*tpr + blk - 1)//blk,), (blk,), (Q, S, pz.x, pz.y, np.int32(pz.R), np.int32(pz.C)))
        return correr
    if isinstance(pz, P.PiezaAtencion):
        att1, att2 = P._ATT; L, C, nwp = pz.L, cfg['trozo'], cfg['warps_bloque']; nt = (L + C - 1) // C
        pm = cp.empty(nt*NQ, cp.float32); pl = cp.empty(nt*NQ, cp.float32); po = cp.empty(nt*NQ*D, cp.float32)
        def correr(i):
            K, V = pz.copias[i % pz.n]
            att1((NKV, nt), (32*nwp,), (pz.q, K, V, pm, pl, po, np.int32(L), np.int32(C), np.float32(1/np.sqrt(D))), shared_mem=nwp*(GQ*2 + GQ*D)*4)
            att2((NQ,), (D,), (pm, pl, po, pz.out, np.int32(nt)))
        return correr
    raise TypeError(type(pz))

class PiezaPalabra:
    """una palabra entera: 28 x (qkv, atencion1024, salida_atencion, mlp) + capa_final, con las mejores configuraciones de la memoria."""
    REQUIERE = ('mlp', 'qkv', 'salida_atencion', 'atencion1024', 'capa_final')
    def __init__(self, memoria, fabrica):
        self.nombre, self.ejes, self.por_palabra = 'palabra', {'grafo': [0, 1]}, 1
        self.cfgs = {n: memoria['piezas'][n]['mejor'] for n in self.REQUIERE}
        self.pz = {n: fabrica(n) for n in self.REQUIERE}
        self.run = {n: lanzador(self.pz[n], self.cfgs[n]) for n in self.REQUIERE}
        self.bytes = sum(self.pz[n].bytes * (1 if n == 'capa_final' else 28) for n in self.REQUIERE if not n.startswith('atencion')) + 28 * self.pz['atencion1024'].bytes
        self.grafo = None; self.s = cp.cuda.Stream(non_blocking=True); self.ref = None
    def _palabra(self):
        for capa in range(28):
            for n in ('qkv', 'atencion1024', 'salida_atencion', 'mlp'): self.run[n](capa)
        self.run['capa_final'](0)
    def medir(self, cfg, rep=20):
        with self.s:
            if cfg['grafo']:
                if self.grafo is None:
                    self._palabra(); self.s.synchronize()            # calienta (compila) fuera de la grabacion
                    self.s.begin_capture(); self._palabra(); self.grafo = self.s.end_capture()
                hacer = lambda: self.grafo.launch(self.s)
            else: hacer = self._palabra
            hacer(); self.s.synchronize()
            salida = self.pz['capa_final'].y.astype(cp.float32).copy()
            if self.ref is None: self.ref = salida
            err = float(cp.max(cp.abs(salida - self.ref)) / (cp.max(cp.abs(self.ref)) + 1e-12))
            for _ in range(3): hacer()
            e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record(self.s)
            for _ in range(rep): hacer()
            e1.record(self.s); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        return ms, self.bytes / ms / 1e6, err, err < 1e-3
