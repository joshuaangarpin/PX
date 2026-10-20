/* px_nucleo.h — NUCLEO COMUN de la PX en C99 (reglas de LI-1.4R-PX v4, patente CA 3,324,737).
   Un solo archivo: se compila para el procesador (gcc/clang/MSVC) y DENTRO de la tarjeta (CUDA/NVRTC,
   definiendo PX_FN como __device__). Sin memoria dinamica, sin estado global: todo vive en px_estado.

   Reglas (del documento ARCHITECTURE.md de PX v4):
   1. Fuera de tolerancia (desviacion > 1): entre las clases elegibles (no bloqueadas, no al maximo, con confianza)
      se sube UNA sola: la de mayor contribucion x confianza / coste. Empates: la de menor indice (orden fijo).
   2. Tras un cambio, la clase queda bloqueada N decisiones.
   3. Devolucion: con desviacion < ratio durante K decisiones seguidas se baja UNA clase (la de mayor coste
      entre las que estan por encima de su minimo y no bloqueadas). La igualdad con el umbral NO libera.
   4. El contador de decisiones sanas se reinicia tras cada cambio y al perder el margen. */
#ifndef PX_NUCLEO_H
#define PX_NUCLEO_H
#ifndef PX_FN
#define PX_FN static inline
#endif
#define PX_MAXC 8

typedef struct {
    int n;                                   /* numero de clases de recurso */
    int nivel[PX_MAXC], nmin[PX_MAXC], nmax[PX_MAXC], bloqueo[PX_MAXC];
    double coste[PX_MAXC];
    int N_bloqueo, K_devolucion, sanos, cambios;
    double ratio;
} px_estado;

PX_FN void px_init(px_estado* e, int n, const double* coste, const int* nmin, const int* nmax, const int* n0,
                   int N_bloqueo, int K_devolucion, double ratio) {
    int i; e->n = n > PX_MAXC ? PX_MAXC : n;
    for (i = 0; i < e->n; i++) { e->coste[i] = coste[i] > 0 ? coste[i] : 1e-300; e->nmin[i] = nmin[i]; e->nmax[i] = nmax[i];
        e->nivel[i] = n0[i]; e->bloqueo[i] = 0; }
    e->N_bloqueo = N_bloqueo; e->K_devolucion = K_devolucion; e->ratio = ratio; e->sanos = 0; e->cambios = 0;
}

/* desv: error/tolerancia (o indicador normalizado: >1 = fuera). contrib[i], conf[i] en [0,1] por clase.
   Devuelve +1 (subio la clase *c), -1 (devolvio la clase *c) o 0 (sin cambio). */
PX_FN int px_decidir(px_estado* e, double desv, const double* contrib, const double* conf, int* c) {
    int i, best = -1; double score = 0.0;
    for (i = 0; i < e->n; i++) if (e->bloqueo[i] > 0) e->bloqueo[i]--;
    if (!(desv <= 1.0)) {                                       /* fuera (o NaN): subir */
        e->sanos = 0;
        for (i = 0; i < e->n; i++)
            if (e->nivel[i] < e->nmax[i] && e->bloqueo[i] == 0 && conf[i] > 0.0) {
                double s = contrib[i]*conf[i]/e->coste[i];
                if (s > score) { score = s; best = i; }
            }
        if (best >= 0) { e->nivel[best]++; e->bloqueo[best] = e->N_bloqueo; e->cambios++; *c = best; return 1; }
        return 0;
    }
    if (desv < e->ratio) {                                      /* con margen: contar y quiza devolver */
        if (++e->sanos >= e->K_devolucion) {
            double cmax = -1.0;
            for (i = 0; i < e->n; i++)
                if (e->nivel[i] > e->nmin[i] && e->bloqueo[i] == 0 && e->coste[i] > cmax) { cmax = e->coste[i]; best = i; }
            if (best >= 0) { e->nivel[best]--; e->bloqueo[best] = e->N_bloqueo; e->sanos = 0; e->cambios++; *c = best; return -1; }
        }
    } else e->sanos = 0;
    return 0;
}
#endif
