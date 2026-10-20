"""Espejo en Python de px_nucleo.h (mismas reglas, linea por linea). Verificado identico al C con prueba_nucleo.py."""
class PxEstado:
    def __init__(s, coste, nmin, nmax, n0, N_bloqueo, K_devolucion, ratio):
        s.n = len(coste); s.coste = [c if c > 0 else 1e-300 for c in coste]; s.nmin = list(nmin); s.nmax = list(nmax)
        s.nivel = list(n0); s.bloqueo = [0]*s.n; s.N = N_bloqueo; s.K = K_devolucion; s.ratio = ratio; s.sanos = 0; s.cambios = 0
    def decidir(s, desv, contrib, conf):
        for i in range(s.n):
            if s.bloqueo[i] > 0: s.bloqueo[i] -= 1
        if not (desv <= 1.0):
            s.sanos = 0; best, score = -1, 0.0
            for i in range(s.n):
                if s.nivel[i] < s.nmax[i] and s.bloqueo[i] == 0 and conf[i] > 0.0:
                    sc = contrib[i]*conf[i]/s.coste[i]
                    if sc > score: score, best = sc, i
            if best >= 0: s.nivel[best] += 1; s.bloqueo[best] = s.N; s.cambios += 1; return 1, best
            return 0, -1
        if desv < s.ratio:
            s.sanos += 1
            if s.sanos >= s.K:
                best, cmax = -1, -1.0
                for i in range(s.n):
                    if s.nivel[i] > s.nmin[i] and s.bloqueo[i] == 0 and s.coste[i] > cmax: cmax, best = s.coste[i], i
                if best >= 0: s.nivel[best] -= 1; s.bloqueo[best] = s.N; s.sanos = 0; s.cambios += 1; return -1, best
        else: s.sanos = 0
        return 0, -1
