/* px.c — conductor PX en C99 (ver px.h). */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "px.h"

unsigned long px_clave(const char* problema, double tol) {          /* FNV-1a del nombre + tolerancia */
    unsigned long h = 2166136261UL; const unsigned char* c = (const unsigned char*)problema;
    char buf[32]; int i;
    while (*c) { h ^= *c++; h *= 16777619UL; h &= 0xffffffffUL; }
    snprintf(buf, sizeof buf, "|%.6g", tol);
    for (i = 0; buf[i]; i++) { h ^= (unsigned char)buf[i]; h *= 16777619UL; h &= 0xffffffffUL; }
    return h;
}
static unsigned long clave_umbral(const char* problema, double tol) { return (px_clave(problema, tol)*16777619UL ^ 0x5a5aUL) & 0xffffffffUL; }
static unsigned long clave_prueba(const char* problema, double tol) { return (px_clave(problema, tol)*16777619UL ^ 0xa5a5UL) & 0xffffffffUL; }
static unsigned long clave_extra(const char* problema, double tol, unsigned long sal) { return (px_clave(problema, tol)*16777619UL ^ sal) & 0xffffffffUL; }
double px_memoria_lee(const px_memoria* m, unsigned long clave, double defecto, int* encontrado) {
    int i; for (i = 0; i < m->n; i++) if (m->clave[i] == clave) { if (encontrado) *encontrado = 1; return m->colchon[i]; }
    if (encontrado) { *encontrado = 0; }
    return defecto;
}
void px_memoria_escribe(px_memoria* m, unsigned long clave, double colchon) {
    int i; for (i = 0; i < m->n; i++) if (m->clave[i] == clave) { m->colchon[i] = colchon; return; }
    if (m->n < PX_MEMO_MAX) { m->clave[m->n] = clave; m->colchon[m->n] = colchon; m->n++; }
}
int px_memoria_guarda(const px_memoria* m, const char* archivo) {
    /* revision 20 oct: se escribe a un temporal y luego se cambia, para que un corte a mitad no deje la memoria rota */
    char tmp[1024]; int i, ok; FILE* f;
    if (strlen(archivo) + 5 > sizeof tmp) return -1;
    strcpy(tmp, archivo); strcat(tmp, ".tmp");
    f = fopen(tmp, "w");
    if (!f) { return -1; }
    for (i = 0; i < m->n; i++) fprintf(f, "%lu %.17g\n", m->clave[i], m->colchon[i]);
    ok = (fflush(f) == 0); if (fclose(f) != 0) ok = 0;
    if (!ok) { remove(tmp); return -1; }
    remove(archivo);                       /* en Windows rename no reemplaza un archivo que ya existe */
    return rename(tmp, archivo) == 0 ? 0 : -1;
}
int px_memoria_carga(px_memoria* m, const char* archivo) {
    unsigned long k; double c; FILE* f = fopen(archivo, "r"); m->n = 0;
    if (!f) { return -1; }
    while (m->n < PX_MEMO_MAX && fscanf(f, "%lu %lf", &k, &c) == 2) px_memoria_escribe(m, k, c);
    fclose(f); return 0;
}

static double recorta(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }
int px_dictamen(double d, double tol) {
    if (!(d == d)) return PX_REF_INCOMPLETA;
    return d <= tol ? PX_DENTRO : (d <= 3*tol ? PX_INDETERMINADO : PX_FUERA);
}
double px_colchon_tras_fallo(double colchon, double d, double tol) { return colchon*recorta(.5*tol/d, 1e-3, .9); }
double px_colchon_aprendido(double colchon, double d, double tol) {
    return recorta(colchon*(d < .25*tol ? 1.25 : 1.0), 1e-3, 30.);
}
double px_error_peor(const double* Y, const double* R, int m, int nv) {     /* peor sistema, error relativo */
    double peor = 0; int s, i;
    for (s = 0; s < m; s++) { double a = 0;
        for (i = 0; i < nv; i++) { double r = R[s*nv+i], e = (Y[s*nv+i]-r)/(fabs(r)+1e-6); a += e*e; }
        a = sqrt(a/nv); if (!(a <= peor)) peor = a; }
    return peor;
}

/* una corrida combinada: los S sistemas a tol*c y la muestra (m) a tol*c/10, en la MISMA llamada al backend */
static long long corrida(const px_backend* be, int S, int nv, int m, double tol, double c, int prec, px_buffers* b,
                         int* subieron, int presu, double hl, int pr, double h0) {
    int s, i, n = S+m; long long ev = 0;
    for (s = 0; s < S; s++) { b->idx[s] = s; b->rtol[s] = tol*c; }
    for (s = 0; s < m; s++) { b->idx[S+s] = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); b->rtol[S+s] = tol*c*.1; }
    be->resolver(be->ctx, n, b->idx, b->rtol, prec, prec == 32 ? presu : 200000, hl, pr, h0, b->Ytmp, b->sttmp);
    for (s = 0; s < n*4; s += 4) ev += b->sttmp[s];
    *subieron = 0;
    if (prec == 32) {      /* precision por sistema: la referencia y los atascados se repiten en 16 cifras */
        int k = 0;
        for (s = 0; s < S; s++) if (b->sttmp[4*s+2] < 0) { b->idx[k] = s; b->rtol[k] = tol*c; k++; }
        *subieron = k;
        for (s = 0; s < m; s++) { b->idx[k+s] = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); b->rtol[k+s] = tol*c*.1; }
        if (k+m > 0) {
            double* Y2 = b->Ytmp + (long long)n*nv; int* st2 = b->sttmp + n*4;   /* segunda mitad de los buffers */
            be->resolver(be->ctx, k+m, b->idx, b->rtol, 64, 200000, hl, pr, h0, Y2, st2);
            for (s = 0; s < (k+m)*4; s += 4) ev += st2[s];
            for (s = 0; s < k; s++) { int d = b->idx[s];
                for (i = 0; i < nv; i++) b->Ytmp[d*nv+i] = Y2[s*nv+i];
                for (i = 0; i < 4; i++) b->sttmp[4*d+i] = st2[4*s+i]; }
            for (s = 0; s < m; s++) { for (i = 0; i < nv; i++) b->Ytmp[(S+s)*nv+i] = Y2[(k+s)*nv+i];
                for (i = 0; i < 4; i++) b->sttmp[4*(S+s)+i] = st2[4*(k+s)+i]; }
        }
    }
    for (s = 0; s < S*nv; s++) b->Y[s] = b->Ytmp[s];
    for (s = 0; s < S*4; s++) b->st[s] = b->sttmp[s];
    for (s = 0; s < m*nv; s++) b->Ref[s] = b->Ytmp[S*nv+s];
    for (s = 0; s < m*4; s++) b->stR[s] = b->sttmp[S*4+s];
    return ev;
}

static double revisar(int S, int nv, int m, const px_buffers* b) {   /* error de la muestra frente a su referencia */
    int s, i; double peor = 0;
    for (s = 0; s < m; s++) {
        int d = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); double a = 0;
        if (b->stR[4*s+2] < 0) return NAN;
        for (i = 0; i < nv; i++) { double r = b->Ref[s*nv+i], e = (b->Y[d*nv+i]-r)/(fabs(r)+1e-6); a += e*e; }
        a = sqrt(a/nv); if (!(a <= peor)) peor = a;
    }
    return peor;
}

px_resultado px_dirigir(const px_backend* be, const char* problema, int S, int nv, double tol,
                        int m, px_memoria* memo, px_buffers* b) {
    px_resultado r; unsigned long k = px_clave(problema, tol); int enc = 0, sub = 0;
    double c = px_memoria_lee(memo, k, 1.0, &enc), d; int presu7 = 20000;
    double hl; int enc_h = 0; unsigned long kh = clave_umbral(problema, tol);
    r.evaluaciones = 0; r.repeticiones = 0; r.subieron_a_16 = 0; r.precision = 64;
    int pr = 0, enc_p = 0; unsigned long kp = clave_prueba(problema, tol);
    unsigned long k0 = clave_extra(problema, tol, 0x1111UL), kprev = clave_extra(problema, tol, 0x2222UL), ktope = clave_extra(problema, tol, 0x3333UL);
    double h0 = 1.0; int enc_0 = 0, enc_prev = 0, enc_tope = 0; double prev, tope;
    hl = px_memoria_lee(memo, kh, 3.0, &enc_h); pr = (int)px_memoria_lee(memo, kp, 0.0, &enc_p); h0 = px_memoria_lee(memo, k0, 1.0, &enc_0);
    prev = px_memoria_lee(memo, kprev, c, &enc_prev); tope = px_memoria_lee(memo, ktope, 0.0, &enc_tope);
    if (!enc_h && S >= 1024) {     /* 0) umbral de rigidez elegido por el propio problema, en la muestra */
        static const double OPC[4] = {1.5, 2.0, 3.0, 4.0}; int s, j; long long mejor = -1, cp[2];
        for (s = 0; s < m; s++) { b->idx[s] = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); b->rtol[s] = tol*c; }
        for (j = 0; j < 4; j++) { long long coste = 0;
            be->resolver(be->ctx, m, b->idx, b->rtol, 64, 200000, OPC[j], 0, 1.0, b->Ytmp, b->sttmp);
            for (s = 0; s < m; s++) { coste += b->sttmp[4*s]; if (b->sttmp[4*s+2] < 0) coste += 1000000000000LL; }
            r.evaluaciones += coste;
            if (mejor < 0 || coste < mejor) { mejor = coste; hl = OPC[j]; } }
        /* v4.4: con ese umbral, la PRUEBA POR COSTE se compara a tol*colchon/10 (lo mas exigente que se corre) */
        for (s = 0; s < m; s++) b->rtol[s] = tol*c*.1;
        for (j = 0; j < 2; j++) { cp[j] = 0;
            be->resolver(be->ctx, m, b->idx, b->rtol, 64, 200000, hl, j, 1.0, b->Ytmp, b->sttmp);
            for (s = 0; s < m; s++) { cp[j] += b->sttmp[4*s]; if (b->sttmp[4*s+2] < 0) cp[j] += 1000000000000LL; }
            r.evaluaciones += cp[j]; }
        pr = (double)cp[1] < .95*(double)cp[0];
        {   /* v4.4: memoria del paso inicial: 1x, 3x o 10x el paso estimado (solo si ahorra mas del 2%) */
            static const double F0[2] = {3.0, 10.0}; long long c1 = mejor, cf; int q;
            for (s = 0; s < m; s++) b->rtol[s] = tol*c;
            for (q = 0; q < 2; q++) { cf = 0;
                be->resolver(be->ctx, m, b->idx, b->rtol, 64, 200000, hl, 0, F0[q], b->Ytmp, b->sttmp);
                for (s = 0; s < m; s++) { cf += b->sttmp[4*s]; if (b->sttmp[4*s+2] < 0) cf += 1000000000000LL; }
                r.evaluaciones += cf;
                if ((double)cf < .98*(double)c1 && cf < mejor) { mejor = cf; h0 = F0[q]; } }
        }
        px_memoria_escribe(memo, kh, hl); px_memoria_escribe(memo, kp, (double)pr); px_memoria_escribe(memo, k0, h0);
    }
    r.umbral = hl; r.prueba = pr; r.paso_inicial = h0;
    if (tol >= 1e-4) {     /* 7 cifras solo con tolerancias flojas (medido) y si la muestra cumple con holgura */
        int s, pmax = 10, atasco = 0; double* Yr = b->Ytmp; int* sr = b->sttmp;   /* 1) referencia de la muestra, 16 cifras */
        double* Y7 = b->Ytmp + (long long)m*nv; int* s7 = b->sttmp + 4*m;
        for (s = 0; s < m; s++) { b->idx[s] = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); b->rtol[s] = tol*c*.1; }   /* v4.4: muestra repartida (antes: los m primeros) */
        be->resolver(be->ctx, m, b->idx, b->rtol, 64, 200000, hl, pr, h0, Yr, sr);
        for (s = 0; s < m; s++) { r.evaluaciones += sr[4*s]; if (sr[4*s+1] > pmax) pmax = sr[4*s+1]; }
        presu7 = 3*pmax;                                   /* presupuesto: 3x los pasos que necesito la referencia */
        for (s = 0; s < m; s++) b->rtol[s] = tol*c;        /* 2) la misma muestra en 7 cifras, con ese presupuesto */
        if (tol*c < 1e-5) atasco = 1;                      /* v4.3: 7 cifras no pueden con tolerancias mas finas */
        else be->resolver(be->ctx, m, b->idx, b->rtol, 32, presu7, hl, pr, h0, Y7, s7);
        if (!atasco) for (s = 0; s < m; s++) { r.evaluaciones += s7[4*s]; if (s7[4*s+2] < 0 || sr[4*s+2] < 0) atasco = 1; }
        if (!atasco) { d = px_error_peor(Y7, Yr, m, nv); if (d <= .5*tol) r.precision = 32; }
    }
    r.evaluaciones += corrida(be, S, nv, m, tol, c, r.precision, b, &sub, presu7, hl, pr, h0); r.subieron_a_16 = sub;
    d = revisar(S, nv, m, b);
    while (d == d && d > tol && r.repeticiones < 2) {                 /* mejorar SOLO si hace falta */
        c = px_colchon_tras_fallo(c, d, tol); r.repeticiones++;
        r.evaluaciones += corrida(be, S, nv, m, tol, c, r.precision, b, &sub, presu7, hl, pr, h0); d = revisar(S, nv, m, b);
    }
    r.dictamen = px_dictamen(d, tol); r.colchon = c; r.error_reviewer = d;
    if (r.dictamen == PX_DENTRO) {   /* v4.4: aprender sin rebotes */
        double nuevo;
        if (r.repeticiones > 0 && enc) { nuevo = enc_prev ? prev : c; tope = 1; }           /* un colchon recordado tuvo que repetirse */
        else if (d > .5*tol && enc_prev) { nuevo = prev; tope = 1; }                       /* al aflojar paso del 50%: vuelve */
        else nuevo = tope > 0 ? c : px_colchon_aprendido(c, d, tol);
        px_memoria_escribe(memo, k, nuevo < 1e-3 ? 1e-3 : (nuevo > 30 ? 30 : nuevo));
        px_memoria_escribe(memo, kprev, c); px_memoria_escribe(memo, ktope, tope);
    }
    return r;
}
