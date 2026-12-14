/* cadena_fusionada.h — PX v3.8: TODO el bucle de pasos DENTRO de la tarjeta (un bloque de hilos = una cadena,
   un hilo = una masa). Nada vuelve al procesador hasta el final: ni el error de cada paso, ni la decision de aceptar,
   ni los golpes, ni el ciclo 5, ni el planificador de picos.
   El MISMO texto se compila:
     - para la tarjeta (NVRTC):  un bloque de 256 hilos por cadena
     - para el procesador (C99): con PX_CPU definido, los "hilos" son un bucle (sirve para verificar en Linux)
   Reglas que reproduce de la v3.7, ahora POR CADENA:
     DOP853 con controlador EVO; ciclo 5 = la linea (3) del bloque anterior abre el bloque; planificador de picos:
     techo de 1.1x el paso que uso el bloque anterior en ese momento; golpe al final de cada bloque. */
#define NN 256
#define GAM 0.6
#define MAXP 1024
#ifdef PX_CPU
  #include <math.h>
  #define NH NN
  #define HIL(i) for (int i = 0; i < NN; i++) {
  #define FINH }
  #define COMP
  #define FN static inline
  #define KERNEL
#else
  #define NH 1
  #define HIL(i) { const int i = threadIdx.x;
  #define FINH } __syncthreads();
  #define COMP __shared__
  #define FN __device__ __forceinline__
  #define KERNEL extern "C" __global__
#endif
#ifdef PX_CPU
  #define H i
#else
  #define H 0
#endif

FN T fuerza(int i, T x0, T v0, const T* sx) {
  T xm = i > 0 ? sx[i-1] : (T)0, xp = i < NN-1 ? sx[i+1] : (T)0, dl = x0-xm, dr = xp-x0;
  return -(dl+dl*dl*dl)+(dr+dr*dr*dr)-(T)GAM*v0;
}

/* una cadena completa (10 bloques). En la tarjeta: b = blockIdx.x. En el procesador: se llama una vez por cadena. */
FN void una_cadena(int b, int B, const T* Y0, T* Yout, const T* AMP, const T* PROF, const double* A, const double* Bw,
                   const double* E5, const double* E3, double rtol, double seg, double fmx, double fmn, double ex,
                   double techo, int ciclo5, long long maxint, int* st,
                   T* x_, T* v_, T (*Kx_)[13], T (*Kv_)[13], T* xn_, T* vn_, T* sx, double* r5, double* r3,
                   double* pt, double* ph, double* nt, double* nh) {
  const double atol = rtol*1e-3;
  long long intentos = 0; int pasos = 0, rech = 0, fallo = 0, np_ = 0;
  double h0 = -1.0;
  HIL(i) x_[H] = Y0[(long long)b*2*NN+i]; v_[H] = Y0[(long long)b*2*NN+NN+i]; FINH
  for (int k = 0; k < 10 && !fallo; k++) {
    double t0 = 10.0*k, t1 = t0+10.0, t = t0, h = (k == 0 || h0 < 0) ? .01 : h0, eold = 1e-4;
    int rej = 0, nn_ = 0;
    HIL(i) sx[i] = x_[H]; FINH
    HIL(i) Kx_[H][0] = v_[H]; Kv_[H][0] = fuerza(i, x_[H], v_[H], sx); FINH
    while (t < t1) {
      double tn = fmin(t+h, t1); h = tn-t;
      T xs, vs;
      for (int s = 1; s < 13; s++) {       /* etapas 1..11 y la final (12) */
        HIL(i)
          T ax = 0, av = 0;
          if (s < 12) { for (int j = 0; j < s; j++) { T c = (T)A[s*13+j]; if (c != (T)0) { ax += c*Kx_[H][j]; av += c*Kv_[H][j]; } } }
          else { for (int j = 0; j < 12; j++) { T c = (T)Bw[j]; if (c != (T)0) { ax += c*Kx_[H][j]; av += c*Kv_[H][j]; } } }
          xs = x_[H]+ax*(T)h; vs = v_[H]+av*(T)h; sx[i] = xs;
          if (s == 12) { xn_[H] = xs; vn_[H] = vs; }
          else { Kx_[H][s] = vs; }            /* la parte de posicion de K no necesita a los vecinos */
          Kv_[H][s] = vs;                     /* provisional: se reemplaza abajo con la fuerza */
        FINH
        HIL(i)
          T x0 = (s == 12) ? xn_[H] : sx[i], v0 = Kv_[H][s];
          Kx_[H][s] = v0; Kv_[H][s] = fuerza(i, x0, v0, sx);
        FINH
      }
      intentos++;
      HIL(i)
        double a5x = 0, a3x = 0, a5v = 0, a3v = 0;
        for (int j = 0; j < 13; j++) { a5x += E5[j]*(double)Kx_[H][j]; a3x += E3[j]*(double)Kx_[H][j];
                                       a5v += E5[j]*(double)Kv_[H][j]; a3v += E3[j]*(double)Kv_[H][j]; }
        double scx = atol+fmax(fabs((double)x_[H]), fabs((double)xn_[H]))*rtol, scv = atol+fmax(fabs((double)v_[H]), fabs((double)vn_[H]))*rtol;
        r5[i] = (a5x/scx)*(a5x/scx)+(a5v/scv)*(a5v/scv); r3[i] = (a3x/scx)*(a3x/scx)+(a3v/scv)*(a3v/scv);
      FINH
      for (int w = NN/2; w > 0; w >>= 1) { HIL(i) if (i < w) { r5[i] += r5[i+w]; r3[i] += r3[i+w]; } FINH }
      double S5 = r5[0], S3 = r3[0];
      double en = (S5 == 0 && S3 == 0) ? 0 : h*S5/sqrt((S5+.01*S3)*2*NN); if (!(en == en)) en = 1e10;
      if (en < 1) {
        double fac = en == 0 ? fmx : fmin(fmx, seg*pow(en, ex)); if (rej) fac = fmin(1., fac);
        eold = fmax(en, 1e-4); t = tn;
        HIL(i) x_[H] = xn_[H]; v_[H] = vn_[H]; Kx_[H][0] = Kx_[H][12]; Kv_[H][0] = Kv_[H][12]; FINH
        if (nn_ < MAXP) { nt[nn_] = tn-h-t0; nh[nn_] = h; } nn_++;
        pasos++; h *= fac;
        if (np_ > 0 && !rej && techo > 0) {          /* planificador de picos: techo sobre el mapa del bloque anterior */
          double tau = t-t0; int q = 0; while (q+1 < np_ && pt[q+1] <= tau) q++;
          h = fmin(h, techo*ph[q]);
        }
        rej = 0;
      } else { h *= fmax(fmn, seg*pow(en, ex)); rej = 1; rech++; }
      if (intentos > maxint) { fallo = 1; break; }
    }
    (void)eold;
    if (nn_ > 4) {                                 /* ciclo 5 (linea 3) y nuevo mapa = este bloque */
      if (ciclo5) h0 = nh[2];
      np_ = nn_ < MAXP ? nn_ : MAXP; for (int q = 0; q < np_; q++) { pt[q] = nt[q]; ph[q] = nh[q]; }
    }
    if (k < 9) { T a = AMP[(long long)(k+1)*B+b]; HIL(i) v_[H] += a*PROF[i]; FINH }
  }
  HIL(i) Yout[(long long)b*2*NN+i] = x_[H]; Yout[(long long)b*2*NN+NN+i] = v_[H]; FINH
  st[4*b] = (int)(intentos > 2000000000LL ? 2000000000LL : intentos); st[4*b+1] = pasos; st[4*b+2] = fallo ? -1 : 1; st[4*b+3] = rech;
}

#ifdef PX_CPU
void cadenas(int B, const T* Y0, T* Yout, const T* AMP, const T* PROF, const double* A, const double* Bw, const double* E5,
             const double* E3, double rtol, double seg, double fmx, double fmn, double ex, double techo, int ciclo5,
             long long maxint, int* st) {
  static T x_[NN], v_[NN], Kx_[NN][13], Kv_[NN][13], xn_[NN], vn_[NN], sx[NN];
  static double r5[NN], r3[NN], pt[MAXP], ph[MAXP], nt[MAXP], nh[MAXP];
  for (int b = 0; b < B; b++)
    una_cadena(b, B, Y0, Yout, AMP, PROF, A, Bw, E5, E3, rtol, seg, fmx, fmn, ex, techo, ciclo5, maxint, st,
               x_, v_, Kx_, Kv_, xn_, vn_, sx, r5, r3, pt, ph, nt, nh);
}
#else
KERNEL void cadenas(int B, const T* Y0, T* Yout, const T* AMP, const T* PROF, const double* A, const double* Bw, const double* E5,
                    const double* E3, double rtol, double seg, double fmx, double fmn, double ex, double techo, int ciclo5,
                    long long maxint, int* st) {
  __shared__ T sx[NN]; __shared__ double r5[NN], r3[NN], pt[MAXP], ph[MAXP], nt[MAXP], nh[MAXP];
  T x_[1], v_[1], Kx_[1][13], Kv_[1][13], xn_[1], vn_[1];
  int b = blockIdx.x; if (b >= B) return;
  una_cadena(b, B, Y0, Yout, AMP, PROF, A, Bw, E5, E3, rtol, seg, fmx, fmn, ex, techo, ciclo5, maxint, st,
             x_, v_, Kx_, Kv_, xn_, vn_, sx, r5, r3, pt, ph, nt, nh);
}
#endif
