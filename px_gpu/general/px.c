/* px.c — conductor PX en C99 (ver px.h). */
#include <math.h>
#include <stdio.h>
#include "px.h"

unsigned long px_clave(const char* problema, double tol) {          /* FNV-1a del nombre + tolerancia */
    unsigned long h = 2166136261UL; const unsigned char* c = (const unsigned char*)problema;
    char buf[32]; int i;
    while (*c) { h ^= *c++; h *= 16777619UL; h &= 0xffffffffUL; }
    snprintf(buf, sizeof buf, "|%.6g", tol);
    for (i = 0; buf[i]; i++) { h ^= (unsigned char)buf[i]; h *= 16777619UL; h &= 0xffffffffUL; }
    return h;
}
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
    int i; FILE* f = fopen(archivo, "w");
    if (!f) { return -1; }
    for (i = 0; i < m->n; i++) fprintf(f, "%lu %.17g\n", m->clave[i], m->colchon[i]);
    fclose(f); return 0;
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
                         int* subieron, int presu) {
    int s, i, n = S+m; long long ev = 0;
    for (s = 0; s < S; s++) { b->idx[s] = s; b->rtol[s] = tol*c; }
    for (s = 0; s < m; s++) { b->idx[S+s] = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); b->rtol[S+s] = tol*c*.1; }
    be->resolver(be->ctx, n, b->idx, b->rtol, prec, prec == 32 ? presu : 200000, b->Ytmp, b->sttmp);
    for (s = 0; s < n*4; s += 4) ev += b->sttmp[s];
    *subieron = 0;
    if (prec == 32) {      /* precision por sistema: la referencia y los atascados se repiten en 16 cifras */
        int k = 0;
        for (s = 0; s < S; s++) if (b->sttmp[4*s+2] < 0) { b->idx[k] = s; b->rtol[k] = tol*c; k++; }
        *subieron = k;
        for (s = 0; s < m; s++) { b->idx[k+s] = (int)((long long)s*(S-1)/(m > 1 ? m-1 : 1)); b->rtol[k+s] = tol*c*.1; }
        if (k+m > 0) {
            double* Y2 = b->Ytmp + (long long)n*nv; int* st2 = b->sttmp + n*4;   /* segunda mitad de los buffers */
            be->resolver(be->ctx, k+m, b->idx, b->rtol, 64, 200000, Y2, st2);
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
    r.evaluaciones = 0; r.repeticiones = 0; r.subieron_a_16 = 0; r.precision = 64;
    if (tol >= 1e-4) {     /* 7 cifras solo con tolerancias flojas (medido) y si la muestra cumple con holgura */
        int s, pmax = 10, atasco = 0; double* Yr = b->Ytmp; int* sr = b->sttmp;   /* 1) referencia de la muestra, 16 cifras */
        double* Y7 = b->Ytmp + (long long)m*nv; int* s7 = b->sttmp + 4*m;
        for (s = 0; s < m; s++) { b->idx[s] = s; b->rtol[s] = tol*c*.1; }
        be->resolver(be->ctx, m, b->idx, b->rtol, 64, 200000, Yr, sr);
        for (s = 0; s < m; s++) { r.evaluaciones += sr[4*s]; if (sr[4*s+1] > pmax) pmax = sr[4*s+1]; }
        presu7 = 3*pmax;                                   /* presupuesto: 3x los pasos que necesito la referencia */
        for (s = 0; s < m; s++) b->rtol[s] = tol*c;        /* 2) la misma muestra en 7 cifras, con ese presupuesto */
        be->resolver(be->ctx, m, b->idx, b->rtol, 32, presu7, Y7, s7);
        for (s = 0; s < m; s++) { r.evaluaciones += s7[4*s]; if (s7[4*s+2] < 0 || sr[4*s+2] < 0) atasco = 1; }
        if (!atasco) { d = px_error_peor(Y7, Yr, m, nv); if (d <= .5*tol) r.precision = 32; }
    }
    r.evaluaciones += corrida(be, S, nv, m, tol, c, r.precision, b, &sub, presu7); r.subieron_a_16 = sub;
    d = revisar(S, nv, m, b);
    while (d == d && d > tol && r.repeticiones < 2) {                 /* mejorar SOLO si hace falta */
        c = px_colchon_tras_fallo(c, d, tol); r.repeticiones++;
        r.evaluaciones += corrida(be, S, nv, m, tol, c, r.precision, b, &sub, presu7); d = revisar(S, nv, m, b);
    }
    r.dictamen = px_dictamen(d, tol); r.colchon = c; r.error_reviewer = d;
    if (r.dictamen == PX_DENTRO) px_memoria_escribe(memo, k, px_colchon_aprendido(c, d, tol));
    return r;
}
