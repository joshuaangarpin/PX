/* px.h — Biblioteca PX (LI-1.4R-PX, patente CA 3,324,737) en C99: el CONDUCTOR completo.
   El calculo lo hace un BACKEND (tarjeta, procesador u otro) que la biblioteca no conoce por dentro,
   igual que li_px_backend_caps en PX v4. Sin memoria dinamica, sin estado global.

   Flujo de px_dirigir() (version general 4.3, igual que px_general.py):
     0. UMBRAL DE RIGIDEZ: con muchos sistemas, prueba la muestra con 1.5 / 2 / 3 / 4 y se queda con el mas barato (y lo recuerda);
     1. elegir PRECISION (7 o 16 cifras) por la regla medida y el colchon recordado (memoria);
     2. UNA corrida: los S sistemas a tol*colchon + una muestra de m sistemas a tol*colchon/10 (referencia interna);
     3. Reviewer: error de la muestra -> dictamen en 3 estados (TraceCore): DENTRO / INDETERMINADO / FUERA;
     4. si queda fuera, repetir mas estricto (objetivo 50% de lo pedido), maximo 2 veces;
     5. aprender: guardar el colchon que funciono (y aflojarlo un poco si sobro mucho margen). */
#ifndef PX_H
#define PX_H
#include "px_nucleo.h"

#define PX_DENTRO 0
#define PX_INDETERMINADO 1
#define PX_FUERA 2
#define PX_REF_INCOMPLETA 3

#define PX_MEMO_MAX 256
typedef struct { unsigned long clave[PX_MEMO_MAX]; double colchon[PX_MEMO_MAX]; int n; } px_memoria;

/* Backend: resuelve S sistemas, cada uno con su tolerancia rtol[s]. precision: 32 o 64. modo 1 = motor PX por sistema.
   Escribe Yout (S x nv) y st (S x 4: evaluaciones, pasos, metodo final o -1 si no termino, cambios de motor).
   Devuelve 0 si fue bien. */
typedef int (*px_resolver_fn)(void* ctx, int S, const int* idx, const double* rtol, int precision,
                              int maxpasos, double umbral, int prueba, double h0, double* Yout, int* st);
/* maxpasos: presupuesto por sistema (atasco). umbral: h*lambda a partir del cual un sistema es rigido (v4.3).
   prueba: 1 = la PX prueba el motor implicito y se queda con el que cuesta menos por unidad de tiempo (v4.4)
   h0: factor sobre el paso inicial estimado, aprendido por problema (v4.4) */
typedef struct {
    const char* nombre;
    px_resolver_fn resolver;
    void* ctx;
} px_backend;

typedef struct {
    int dictamen, repeticiones, precision, subieron_a_16;
    double colchon, error_reviewer, umbral, paso_inicial; int prueba;
    long long evaluaciones;
} px_resultado;

unsigned long px_clave(const char* problema, double tol);
double px_memoria_lee(const px_memoria* m, unsigned long clave, double defecto, int* encontrado);
void px_memoria_escribe(px_memoria* m, unsigned long clave, double colchon);
int px_memoria_guarda(const px_memoria* m, const char* archivo);
int px_memoria_carga(px_memoria* m, const char* archivo);

int px_dictamen(double d, double tol);
double px_colchon_tras_fallo(double colchon, double d, double tol);
double px_colchon_aprendido(double colchon, double d, double tol);
double px_error_peor(const double* Y, const double* R, int m, int nv);

/* Trabajo: el llamador da los buffers (sin malloc): Y (S x nv), st (S x 4), Ys/Ref (m x nv), sts (m x 4),
   idx (S + m enteros), rtol (S + m doubles). */
typedef struct { double* Y; int* st; double* Ref; int* stR; int* idx; double* rtol; double* Ytmp; int* sttmp; } px_buffers;

px_resultado px_dirigir(const px_backend* be, const char* problema, int S, int nv, double tol,
                        int m, px_memoria* memo, px_buffers* b);
#endif
