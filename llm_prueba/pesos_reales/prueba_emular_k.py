# Emula, fila por fila, exactamente los indices de gemv_q4k y gemv_q6k y compara con la descuantizacion de gguf_mini.
import sys, numpy as np, struct
sys.path.insert(0, '.')
from gguf_mini import GGUF, BLOQUE, deq_q4_k, deq_q6_k
g = GGUF(sys.argv[1])
h2f = lambda b, o: np.frombuffer(bytes(b[o:o+2]), np.float16)[0].astype(np.float32)
def q4k_fila(fw, x, nsb):
    a = 0.0
    for j in range(nsb*8):
        b = fw[(j>>3)*144:(j>>3)*144+144]; js = j & 7; sc = b[4:16]
        if js < 4: s, m = sc[js] & 63, sc[js+4] & 63
        else: s = (sc[js+4] & 0xF) | ((sc[js-4] >> 6) << 4); m = (sc[js+4] >> 4) | ((sc[js] >> 6) << 4)
        q = b[16+(js>>1)*32:16+(js>>1)*32+32].astype(np.int32)
        q = (q >> 4) if js & 1 else (q & 15)
        xs = x[(j>>3)*256+js*32:(j>>3)*256+js*32+32]
        a += h2f(b,0)*float(s)*float((q*xs).sum()) - h2f(b,2)*float(m)*float(xs.sum())
    return a
def q6k_fila(fw, x, nsb):
    a = 0.0
    for j in range(nsb*4):
        b = fw[(j>>2)*210:(j>>2)*210+210].astype(np.int32); h, gg = (j>>1)&1, j&1
        ql = b[64*h+16*gg:]; qh = b[128+32*h+16*gg:]; sc = b[192+8*h+gg:].astype(np.uint8).view(np.int8).astype(np.float32)
        d = np.frombuffer(bytes(fw[(j>>2)*210+208:(j>>2)*210+210]), np.float16)[0].astype(np.float32)
        xb = x[(j>>2)*256+128*h+16*gg:]
        t = np.arange(16); L0, L1, Hh = ql[t], ql[t+32], qh[t]
        s1 = (((L0&15)|((Hh&3)<<4))-32) @ xb[t]; s2 = (((L1&15)|(((Hh>>2)&3)<<4))-32) @ xb[t+32]
        s3 = (((L0>>4)|(((Hh>>4)&3)<<4))-32) @ xb[t+64]; s4 = (((L1>>4)|(((Hh>>6)&3)<<4))-32) @ xb[t+96]
        a += d*(sc[0]*s1 + sc[2]*s2 + sc[4]*s3 + sc[6]*s4)
    return a
rng = np.random.default_rng(1)
for nombre in ['blk.3.ffn_gate.weight', 'blk.5.attn_q.weight', 'blk.3.ffn_down.weight', 'blk.0.attn_v.weight', 'token_embd.weight']:
    tipo, forma, crudo = g.crudo(nombre); C, R = forma; nsb = C//256; pb, bb = BLOQUE[tipo]; fb = C//pb*bb
    x = rng.standard_normal(C).astype(np.float32); peor = 0
    for r in rng.integers(0, R, 6):
        fw = np.asarray(crudo[r*fb:(r+1)*fb])
        ref = float((deq_q4_k if tipo=='Q4_K' else deq_q6_k)(fw).astype(np.float64) @ x)
        emu = q4k_fila(fw, x, nsb) if tipo=='Q4_K' else q6k_fila(fw, x, nsb)
        peor = max(peor, abs(emu-ref)/max(abs(ref),1e-9))
    print(f'{nombre:24s} {tipo} {R}x{C}  error relativo peor: {peor:.2e}')
