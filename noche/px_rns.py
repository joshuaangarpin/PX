"""PRUEBA: la idea de Josh del 'entero aparte' (RNS + contador de vueltas) en la tarjeta.
Un numero grande se guarda como sus RESTOS frente a 5 primos de ~31 bits (cada resto cabe en la tarjeta y se multiplica
en paralelo, sin acarreos). Eso solo cubre hasta M = p1*...*p5 (~46 cifras). La idea de Josh: llevar APARTE un numero
aproximado (double) que dice cuantas VUELTAS dio el resultado alrededor de M; con eso se reconstruye exacto mas alla de M.
Se mide: (1) que el resultado sea EXACTO comparado con los enteros de Python, (2) hasta cuantas cifras funciona,
(3) velocidad en la tarjeta frente al procesador (enteros de Python). Resultado: rns_res.txt"""
import time, random, sys
import numpy as np

P = [2147483647, 2147483629, 2147483587, 2147483579, 2147483563]      # 5 primos < 2^31
M = 1
for p in P: M *= p
Mi = [M//p for p in P]; inv = [pow(Mi[i] % P[i], -1, P[i]) for i in range(5)]

def crt(res):
    return sum(int(r)*Mi[i]*inv[i] for i, r in enumerate(res)) % M

def log(m, f=[None]):
    print(m, flush=True)
    with open('rns_res.txt', 'a', encoding='utf-8') as fh: fh.write(m+'\n')

def main():
    try:
        import cupy as cp; xp = cp; dev = 'GPU'
    except Exception:
        xp = np; dev = 'CPU (sin tarjeta)'
    log(f'dispositivo: {dev}; M tiene {len(str(M))} cifras')
    rnd = random.Random(3)
    for cifras in (20, 23, 26, 29, 31, 33):            # cada factor; el producto tiene ~2x cifras
        N = 1_000_000
        A = [rnd.randrange(10**(cifras-1), 10**cifras) for _ in range(N)]
        B = [rnd.randrange(10**(cifras-1), 10**cifras) for _ in range(N)]
        # procesador: enteros exactos de Python
        t0 = time.perf_counter(); C = [a*b for a, b in zip(A, B)]; t_cpu = time.perf_counter()-t0
        # tarjeta: restos (sin contar la preparacion, que en un uso real se hace una vez)
        ra = np.array([[a % p for p in P] for a in A], dtype=np.uint64); rb = np.array([[b % p for p in P] for b in B], dtype=np.uint64)
        fa = np.array([float(a) for a in A]); fb = np.array([float(b) for b in B])
        pr = np.array(P, dtype=np.uint64)
        gA, gB, gP, gFA, gFB = (xp.asarray(x) for x in (ra, rb, pr, fa, fb))
        for _ in range(2):                              # calentar
            rc = (gA*gB) % gP; fc = gFA*gFB
        if dev == 'GPU': cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            rc = (gA*gB) % gP; fc = gFA*gFB           # restos exactos + numero aproximado aparte (las 'vueltas')
        if dev == 'GPU': cp.cuda.Stream.null.synchronize()
        t_gpu = (time.perf_counter()-t0)/10
        rc = rc.get() if dev == 'GPU' else rc; fc = fc.get() if dev == 'GPU' else fc
        # reconstruccion y comprobacion en una muestra
        ok_solo = ok_vueltas = 0; n = 2000
        for k in rnd.sample(range(N), n):
            base = crt(rc[k]); ok_solo += (base == C[k])
            v = round((fc[k]-base)/M)                  # cuantas vueltas dio alrededor de M (lo lleva el numero aparte)
            ok_vueltas += (base+v*M == C[k])
        log(f'factores de {cifras} cifras (producto ~{2*cifras}): exactos solo con restos {ok_solo}/{n} | con el entero aparte {ok_vueltas}/{n} | '
            f'procesador {t_cpu*1e3:.0f} ms, {dev} {t_gpu*1e3:.1f} ms por millon de productos')
    log('LISTO')

if __name__ == '__main__': main()
