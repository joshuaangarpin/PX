/* Motor PX para "igualdad", generado por PXL a partir de las ecuaciones de la IA. C99, sin memoria dinamica.
   Funcion de entrada: resolver(...) ; ver px_general.py para el significado de cada argumento. */
#include <math.h>
#define PX_FN static inline
#define PX_GLOBAL
#define __device__
#define __forceinline__ inline
typedef struct {int x;} d3; static d3 blockIdx, threadIdx, blockDim={128};
#define PX_IMP 3
/* px_nucleo.h â€” NUCLEO COMUN de la PX en C99 (reglas de LI-1.4R-PX v4, patente CA 3,324,737).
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

#ifndef PX_IMP
#define PX_IMP 3
#endif
#define NV 3
#define NP 3
typedef double T;
__device__ __forceinline__ void rhs_u(T t, const T* y, T* dy, const T* p){     dy[0] = y[1];
    dy[1] = ((((-p[0])*y[0])+(p[1]*exp(((-p[2])*t))))+((T)(9.81)*sin(fmax((T)(0.0),y[0])))); }
__device__ __forceinline__ void rhs(T t, const T* y, T* dy, const T* p){ (void)t; rhs_u(y[2], y, dy, p); dy[2]=(T)1; }
__device__ __forceinline__ void jac_exacto(T t_, const T* y, const T* p, T J[NV][NV]){ (void)t_; T t = y[2];
  J[0][0] = (T)0;
  J[0][1] = (T)(1.0);
  J[0][2] = (T)0;
  J[1][0] = ((-p[0])+((T)(9.81)*(cos(fmax((T)(0.0),y[0]))*((((-y[0]))>=0)?((T)(0.0)):((T)(1.0))))));
  J[1][1] = ((T)(9.81)*(cos(fmax((T)(0.0),y[0]))*((((-y[0]))>=0)?((T)(0.0)):((T)(0.0)))));
  J[1][2] = ((p[1]*(exp(((-p[2])*t))*(-p[2])))+((T)(9.81)*(cos(fmax((T)(0.0),y[0]))*((((-y[0]))>=0)?((T)(0.0)):((T)(0.0))))));
  J[2][0] = (T)0;
  J[2][1] = (T)0;
  J[2][2] = (T)0; }
#define NPK 0
#define PKV 0
#define PKPARA 0
#define PKVOL -1
#define PKREP 1e-06

#define SW_RESTAURA 0
#define NSW 1
__device__ __forceinline__ void sw(T t, const T* y, const T* p, double* g){ (void)t; (void)p;
  g[0] = (double)((-y[0])); }
__device__ void lu(T W[NV][NV], int* piv){
  for(int c=0;c<NV;c++){ int pm=c; for(int r=c+1;r<NV;r++) if(fabs((double)W[r][c])>fabs((double)W[pm][c])) pm=r; piv[c]=pm;
    if(pm!=c) for(int k=0;k<NV;k++){ T tt=W[c][k]; W[c][k]=W[pm][k]; W[pm][k]=tt; }
    for(int r=c+1;r<NV;r++){ T m=W[r][c]/W[c][c]; W[r][c]=m; for(int k=c+1;k<NV;k++) W[r][k]-=m*W[c][k]; } } }
__device__ void sol(T W[NV][NV], const int* piv, T* b){
  for(int c=0;c<NV;c++){ if(piv[c]!=c){T tt=b[c];b[c]=b[piv[c]];b[piv[c]]=tt;} for(int r=c+1;r<NV;r++) b[r]-=W[r][c]*b[c]; }
  for(int r=NV-1;r>=0;r--){ T a=b[r]; for(int k=r+1;k<NV;k++) a-=W[r][k]*b[k]; b[r]=a/W[r][r]; } }
__device__ void lun(T* W, int n, int* piv){
  for(int c=0;c<n;c++){ int pm=c; for(int r=c+1;r<n;r++) if(fabs((double)W[r*n+c])>fabs((double)W[pm*n+c])) pm=r; piv[c]=pm;
    if(pm!=c) for(int k=0;k<n;k++){ T tt=W[c*n+k]; W[c*n+k]=W[pm*n+k]; W[pm*n+k]=tt; }
    for(int r=c+1;r<n;r++){ T m=W[r*n+c]/W[c*n+c]; W[r*n+c]=m; for(int k=c+1;k<n;k++) W[r*n+k]-=m*W[c*n+k]; } } }
__device__ void sol_n(const T* W, int n, const int* piv, T* b){
  for(int c=0;c<n;c++){ if(piv[c]!=c){T tt=b[c];b[c]=b[piv[c]];b[piv[c]]=tt;} for(int r=c+1;r<n;r++) b[r]-=W[r*n+c]*b[c]; }
  for(int r=n-1;r>=0;r--){ T a=b[r]; for(int k=r+1;k<n;k++) a-=W[r*n+k]*b[k]; b[r]=a/W[r*n+r]; } }
__device__ T rmsn(const T* e){ double s=0; for(int i=0;i<NV;i++) s+=(double)e[i]*(double)e[i]; return (T)sqrt(s/NV); }
PX_GLOBAL void resolver(int S, const T* Y0, const T* P, double t0, double t1, const double* RT, double atolf, double hlim, int prueba_on, double h0fac,
    int modo, int maxpasos, const double* A, const double* Bv, const double* E5, const double* E3, T* Yout, int* st, double* PK){
  int s=blockIdx.x*blockDim.x+threadIdx.x; if(s>=S) return;
  const double rtol=RT[s], atol=RT[s]*atolf;   /* tolerancia PROPIA de cada sistema */
  T X[3][3][NV];
  T y[NV], yn[NV], K[13][NV], tmp[NV], ys11[NV], J[NV][NV], W[NV][NV], k1[NV], k2[NV], f0[NV]; int piv[NV];
  const T* p=P+(long long)s*NP; for(int i=0;i<NV;i++) y[i]=Y0[(long long)s*NV+i];
  T RLr[NV*NV], RLc[4*NV*NV], RQ[NV][3], ry_old[NV]; int rpr[NV], rpc[2*NV], rj_ok=0, rj_cur=0, rlu_ok=0, rsol=0; double rt_old=0, rh_old=1, rh_prev=-1, ren_old=-1;
  int prueba=0, chl=0, i_pasos=0; long long e_nf0=0, i_nf0=0; double e_t0=t0, i_t0=t0, rate_e=0; int e_st0=0, bloq_pr=0, lock_pr=50;
  double t=t0; int metodo=(modo==2)?2:((modo==3)?1:((modo==4)?3:0)), nst=0, nrej=0, nf=0, rig=0, nosti=0, cambio=0;
  rhs((T)t,y,K[0],p); nf++;
  /* paso inicial (Hairer) */
  double h=1e-6*(t1-t0); { double d0=0,d1=0; for(int i=0;i<NV;i++){ double sc=atol+fabs((double)y[i])*rtol; d0+=pow((double)y[i]/sc,2); d1+=pow((double)K[0][i]/sc,2);} d0=sqrt(d0/NV); d1=sqrt(d1/NV);
    if(d0>1e-5&&d1>1e-5){ h=0.01*d0/d1; }
    h*=h0fac;   /* v4.4: memoria del paso inicial (factor aprendido por problema) */
    if(h>t1-t0){ h=t1-t0; } }
  int rej=0, cruzo_sw=0; double hsave_sw=0; (void)cruzo_sw; (void)hsave_sw;
  /* NUCLEO COMUN C99 (px_nucleo.h): una clase de recurso = METODO (0 explicito, 1 implicito), bloqueo 10 pasos,
     devolucion tras 15 pasos con margen. Asi cada sistema sube al implicito Y vuelve al explicito cuando deja de ser rigido. */
  px_estado E; { double cs=1; int a0=0,a1=1,n0=metodo==2?0:metodo; px_init(&E,1,&cs,&a0,&a1,&n0,10,15,1.0); }
  double uno=1.0;
  int fin_pk=0; (void)fin_pk;
#if NPK>0
  /* v4.6: PAQUETES POR MEDIO CICLO. Tras cada paso aceptado se mira el tramo con un polinomio de Hermite (los valores y las
     derivadas en los dos extremos, como la serie de Taylor del video): donde cruza cero (fin de un medio ciclo) y donde tiene su
     maximo. Cada medio ciclo deja un paquete: [hora del cruce, cuanto duro, altura maxima, cambio del log-volumen de la nube]. */
  double* pk=PK+(long long)s*(3+4*NPK); pk[0]=0; pk[1]=0; pk[2]=t1;
  T ypk[NV], fpk[NV], fq[NV]; for(int i=0;i<NV;i++){ ypk[i]=y[i]; fpk[i]=K[0][i]; }
  double tp=t, tcru=-1, lvcru=0, amax=0; int npk=0, parado=0;
#endif
  while(t<t1 && nst<maxpasos){
#if NPK>0
    if(t>tp){ rhs((T)t,y,fq,p); nf++;
      double hh=t-tp, y0=(double)ypk[PKV], y1=(double)y[PKV], f0=hh*(double)fpk[PKV], f1=hh*(double)fq[PKV];
#define HER(th,a0,a1,b0,b1) ((2*(th)*(th)*(th)-3*(th)*(th)+1)*(a0)+((th)*(th)*(th)-2*(th)*(th)+(th))*(b0)+(-2*(th)*(th)*(th)+3*(th)*(th))*(a1)+((th)*(th)*(th)-(th)*(th))*(b1))
#define DHER(th,a0,a1,b0,b1) ((6*(th)*(th)-6*(th))*(a0)+(3*(th)*(th)-4*(th)+1)*(b0)+(-6*(th)*(th)+6*(th))*(a1)+(3*(th)*(th)-2*(th))*(b1))
      double the=-1; if((f0<0)!=(f1<0)){ double lo=0,hi=1; for(int it=0;it<60;it++){ double m=.5*(lo+hi); if((DHER(m,y0,y1,f0,f1)<0)==(f0<0)) lo=m; else hi=m; } the=.5*(lo+hi); }
      double thc=-1; if((y0<0)!=(y1<0)){ double lo=0,hi=1; for(int it=0;it<60;it++){ double m=.5*(lo+hi); if((HER(m,y0,y1,f0,f1)<0)==(y0<0)) lo=m; else hi=m; } thc=.5*(lo+hi); }
      double aext=-1;
      if(the>=0){ /* v4.6: la altura maxima se afina con 16 subpasos RK4 desde el inicio del paso hasta el maximo (el polinomio
                    de Hermite solo da ~1e-6; asi baja al error del propio paso) */
        T z[NV], zk[4][NV], zt[NV]; for(int i=0;i<NV;i++) z[i]=ypk[i]; double hs=the*hh/16, tz=tp;
        for(int m=0;m<16;m++){ rhs((T)tz,z,zk[0],p); for(int i=0;i<NV;i++) zt[i]=z[i]+(T)(.5*hs)*zk[0][i];
          rhs((T)(tz+.5*hs),zt,zk[1],p); for(int i=0;i<NV;i++) zt[i]=z[i]+(T)(.5*hs)*zk[1][i];
          rhs((T)(tz+.5*hs),zt,zk[2],p); for(int i=0;i<NV;i++) zt[i]=z[i]+(T)hs*zk[2][i];
          rhs((T)(tz+hs),zt,zk[3],p); for(int i=0;i<NV;i++) z[i]+=(T)(hs/6)*(zk[0][i]+2*zk[1][i]+2*zk[2][i]+zk[3][i]); tz+=hs; }
        nf+=64; aext=fabs((double)z[PKV]); }
      if(the>=0 && (thc<0 || the<thc)) amax=fmax(amax,aext);
      if(thc>=0){
        double tc=tp+thc*hh, lv=0;
        if(PKVOL>=0) lv=HER(thc,(double)ypk[PKVOL],(double)y[PKVOL],hh*(double)fpk[PKVOL],hh*(double)fq[PKVOL]);
        if(tcru>=0 && npk<NPK){ double* q=pk+3+4*npk; q[0]=tc; q[1]=tc-tcru; q[2]=amax; q[3]=(PKVOL>=0)?lv-lvcru:0; npk++;
          if(PKPARA && npk>=3){ double* r=q-8; /* v4.6: se compara con el medio ciclo de la MISMA polaridad (dos atras): los medios ciclos positivo y negativo pueden ser distintos */ if(fabs(q[1]-r[1])<=PKREP*fabs(q[1]) && fabs(q[2]-r[2])<=PKREP*fabs(q[2])) parado=1; } }
        tcru=tc; lvcru=lv; amax=0;
        if(the>thc) amax=aext; }
      amax=fmax(amax,fabs(y1)*((thc>=0)?1:1));
      pk[0]=npk; for(int i=0;i<NV;i++){ ypk[i]=y[i]; fpk[i]=fq[i]; } tp=t;
      if(parado || (npk>=NPK && pk[2]==t1)){ pk[1]=parado; pk[2]=t; if(parado){ fin_pk=1; break; } }
    }
#endif
    if(t+h>t1){ h=t1-t; }
    if(h<=0){ break; }
    if(metodo==0){ /* ---------- DOP853 ---------- */
      double th_et=2; (void)th_et;
#if NSW>0
      double gq0[NSW], gq[NSW]; sw((T)t,y,p,gq0);
#endif
      for(int st_=1;st_<12;st_++){ for(int i=0;i<NV;i++){ double a=0; for(int j=0;j<st_;j++) a+=A[st_*13+j]*(double)K[j][i]; tmp[i]=y[i]+(T)(h*a);}
        rhs((T)(t+h*0),tmp,K[st_],p); if(st_==11) for(int i=0;i<NV;i++) ys11[i]=tmp[i];
#if NSW>0
        /* v4.5: la esquina tambien se busca en los puntos intermedios del paso (si la funcion toca cero y vuelve dentro del paso,
           el principio y el final tienen el mismo signo y no se veria) */
        { double ci=0; for(int j=0;j<st_;j++) ci+=A[st_*13+j]; sw((T)(t+h*ci),tmp,p,gq);
          for(int k_=0;k_<NSW;k_++) if((gq0[k_]<0)!=(gq[k_]<0) && ci<th_et) th_et=ci; }
#endif
      }
      for(int i=0;i<NV;i++){ double a=0; for(int j=0;j<12;j++) a+=Bv[j]*(double)K[j][i]; yn[i]=y[i]+(T)(h*a);}
      rhs((T)(t+h),yn,K[12],p); nf+=12;
      double s5=0,s3=0; for(int i=0;i<NV;i++){ double a5=0,a3=0; for(int j=0;j<13;j++){a5+=E5[j]*(double)K[j][i]; a3+=E3[j]*(double)K[j][i];}
        double sc=atol+fmax(fabs((double)y[i]),fabs((double)yn[i]))*rtol; s5+=pow(a5/sc,2); s3+=pow(a3/sc,2);}
      double en=(s5==0&&s3==0)?0:h*s5/sqrt((s5+.01*s3)*NV); if(!(en==en)) en=1e10;
      int quiebre=0;
#if NSW>0
      /* v4.5: PUNTOS DE QUIEBRE (max/min de PXL). Si una esquina cae dentro del paso, el paso se acorta para llegar justo
         antes y la esquina se cruza con un paso diminuto (hsw). Asi el error en la esquina queda por debajo de lo pedido. */
      if(en<1){ double g0[NSW], g1[NSW], th=2; sw((T)t,y,p,g0); sw((T)(t+h),yn,p,g1);
        for(int k_=0;k_<NSW;k_++) if((g0[k_]<0)!=(g1[k_]<0)){ double q_=g0[k_]/(g0[k_]-g1[k_]); if(q_<th) th=q_; }
        if(th_et<=1 && th>1) th=th_et*0.5;   /* toca cero dentro del paso y vuelve: se acorta hasta antes del primer punto que lo vio */
        double hsw=(t1-t0)*fmax(rtol*1e-2,1e-15);
        if(th<=1 && h>4*hsw){ double dist=th*h; if(hsave_sw<h) hsave_sw=h;
          h = (dist>hsw) ? 0.98*dist : dist+hsw; quiebre=1; nrej++; }
        else if(th<=1) cruzo_sw=1; }
#endif
      if(quiebre){ /* paso rehecho mas corto: se vuelve a intentar desde el mismo punto */ }
      else if(en<1){
        /* detector de rigidez (Hairer): h*|f(yn)-f(y11)|/|yn-y11| */
        double num=0,den=0; for(int i=0;i<NV;i++){ num+=pow((double)K[12][i]-(double)K[11][i],2); den+=pow((double)yn[i]-(double)ys11[i],2);}
        double hl=(den>0)?h*sqrt(num/den):0.0; if(hl>hlim){ rig++; nosti=0; } else if(++nosti>=6){ rig=0; }   /* regla original de Hairer: se borra tras 6 pasos no rigidos seguidos */
        double fac=en==0?10:fmin(10.,.9*pow(en,-1./8)); if(rej) fac=fmin(1.,fac);
        t+=h; for(int i=0;i<NV;i++){ y[i]=yn[i]; K[0][i]=K[12][i]; } h*=fac; nst++; rej=0;
        if(cruzo_sw){ if(SW_RESTAURA && hsave_sw>h) h=hsave_sw; hsave_sw=0; cruzo_sw=0; }   /* cruzada la esquina, vuelve al paso de antes */
        if(modo==1){ double conf=(rig>=3)?1.0:0.0; int cl; if(px_decidir(&E,hl/hlim,&uno,&conf,&cl)==1){ metodo=PX_IMP; cambio++; rj_ok=0; rsol=0; rh_prev=-1;
          if(cambio>1 && E.N_bloqueo<100000) E.N_bloqueo*=4; /* rebote: el bloqueo crece (histeresis adaptativa) */ } }      /* la PX decide: este sistema es rigido */
        /* v4.4: PRUEBA POR COSTE. Si hay algo de rigidez (h*lambda > 0.3*umbral) pero no basta para el umbral, la PX PRUEBA el
           implicito unos pasos y se queda con el que cuesta menos evaluaciones por unidad de tiempo (medido, no supuesto). */
        if(prueba_on && modo==1 && metodo==0){
          if(hl>0.3*hlim) chl++; else chl=0;
          if(nst-e_st0>=20 && chl>=3 && nst>=bloq_pr){
            rate_e=(double)(nf-e_nf0)/fmax(t-e_t0,1e-300);
            metodo=PX_IMP; cambio++; rj_ok=0; rsol=0; rh_prev=-1; prueba=1; i_nf0=nf; i_t0=t; i_pasos=0; } }
      } else { h*=fmax(.2,.9*pow(en,-1./8)); nrej++; rej=1; }
    } else if(metodo==1){ /* ---------- EXT3: Euler linealmente implicito + extrapolacion 1,2,3 (orden 3, verificado) ---------- */
      for(int i=0;i<NV;i++) f0[i]=K[0][i];
      jac_exacto((T)t,y,p,J); { int malo_=0; for(int i_=0;i_<NV;i_++) for(int j_=0;j_<NV;j_++) if(!(fabs((double)J[i_][j_])<1e300)) malo_=1; if(malo_){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
        tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)f0[i])/d); }
      nf+=NV; } else nf+=1; }
      for(int q=0;q<3;q++){ int n=q+1; double hs=h/n;
        for(int i=0;i<NV;i++) for(int j=0;j<NV;j++) W[i][j]=(T)((i==j?1.0:0.0)-hs*(double)J[i][j]);
        lu(W,piv); for(int i=0;i<NV;i++){ tmp[i]=y[i]; k1[i]=f0[i]; }
        for(int k=0;k<n;k++){ for(int i=0;i<NV;i++) k2[i]=(T)hs*k1[i]; sol(W,piv,k2); for(int i=0;i<NV;i++) tmp[i]+=k2[i];
          if(k<n-1){ rhs((T)(t+(k+1)*hs),tmp,k1,p); nf++; } }
        for(int i=0;i<NV;i++) X[q][0][i]=tmp[i]; }
      for(int j=1;j<3;j++) for(int k=1;k<=j;k++){ double r=(double)(j+1)/(double)(j+1-k)-1.0;
        for(int i=0;i<NV;i++) X[j][k][i]=X[j][k-1][i]+(T)(((double)X[j][k-1][i]-(double)X[j-1][k-1][i])/r); }
      double s2=0; for(int i=0;i<NV;i++){ yn[i]=X[2][2][i]; double e=(double)X[2][2][i]-(double)X[2][1][i];
        double sc=atol+fmax(fabs((double)y[i]),fabs((double)yn[i]))*rtol; s2+=pow(e/sc,2);} 
      double en=sqrt(s2/NV); if(!(en==en)) en=1e10;
      if(en<=1){ t+=h; for(int i=0;i<NV;i++) y[i]=yn[i]; rhs((T)t,y,K[0],p); nf++; nst++;
        double fac=en==0?5:fmin(5.,.9*pow(en,-1./3)); if(rej) fac=fmin(1.,fac); h*=fac; rej=0;
        if(modo==1){ /* devolucion: si h*|J| cabe en la estabilidad del explicito durante 15 pasos, vuelve al explicito */
          double nj=0; for(int i=0;i<NV;i++){ double r=0; for(int j=0;j<NV;j++) r+=fabs((double)J[i][j]); if(r>nj) nj=r; }
          double conf=1.0; int cl; if(px_decidir(&E,(h/fac)*nj/6.1,&uno,&conf,&cl)==-1){ metodo=0; rig=0; cambio++; } } }
      else { h*=fmax(.2,.9*pow(en,-1./3)); nrej++; rej=1; }
    } else if(metodo==3){ /* ---------- RADAU IIA (orden 5, como Radau de SciPy/Hairer; LU compleja como sistema real 2NV) ---------- */
      const double S6=2.449489742783178, MUR=3.0+2.080083823051904-1.442249570307408;
      const double MUCa=3.0+0.5*(1.442249570307408-2.080083823051904), MUCb=-3.050430199247411;
      const double CC[3]={(4-S6)/10,(4+S6)/10,1}, EE[3]={(-13-7*S6)/3,(-13+7*S6)/3,-1.0/3};
      const double TT[3][3]={{0.09443876248897524,-0.14125529502095421,0.03002919410514742},{0.25021312296533332,0.20412935229379994,-0.38294211275726192},{1,1,0}};
      const double TI[3][3]={{4.17871859155190428,0.32768282076106237,0.52337644549944951},{-4.17871859155190428,-0.32768282076106237,0.47662355450055044},{0.50287263494578682,-2.57192694985560522,0.59603920482822492}};
      const double PP[3][3]={{13.0/3+7*S6/3,-23.0/3-22*S6/3,10.0/3+5*S6},{13.0/3-7*S6/3,-23.0/3+22*S6/3,10.0/3-5*S6},{1.0/3,-8.0/3,10.0/3}};
      double ntol=fmax(10*2.2e-16/rtol,fmin(0.03,sqrt(rtol)));
      if(!rj_ok){ jac_exacto((T)t,y,p,J); { int malo_=0; for(int i_=0;i_<NV;i_++) for(int j_=0;j_<NV;j_++) if(!(fabs((double)J[i_][j_])<1e300)) malo_=1; if(malo_){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
          tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)K[0][i])/d); }
        nf+=NV; } else nf+=1; } rj_ok=1; rj_cur=1; rlu_ok=0; }
      int conv=0, nit=0; double rate=-1; T Zs[3][NV];
      while(1){ /* intento de paso */
        if(t+h>t1) h=t1-t;
        if(nrej>maxpasos){ nst=maxpasos; break; }
        if(h<10*2.2e-16*fabs(t)+1e-300){ if(t1-t<=1e-12*fabs(t1)){ t=t1; break; } nst=maxpasos; break; }
        for(int q=0;q<3;q++) for(int i=0;i<NV;i++){ if(rsol){ double x=(t+h*CC[q]-rt_old)/rh_old, a=0, xp=x; for(int k=0;k<3;k++){ a+=(double)RQ[i][k]*xp; xp*=x; } Zs[q][i]=(T)(ry_old[i]+a-(double)y[i]); } else Zs[q][i]=0; }
        conv=0;
        while(!conv){
          if(!rlu_ok){ for(int i=0;i<NV;i++) for(int j=0;j<NV;j++){ RLr[i*NV+j]=(T)((i==j?MUR/h:0.0)-(double)J[i][j]);
                RLc[i*2*NV+j]=(T)((i==j?MUCa/h:0.0)-(double)J[i][j]); RLc[(i+NV)*2*NV+j+NV]=RLc[i*2*NV+j];
                RLc[i*2*NV+j+NV]=(T)(i==j?-MUCb/h:0.0); RLc[(i+NV)*2*NV+j]=(T)(i==j?MUCb/h:0.0); }
              lun(RLr,NV,rpr); lun(RLc,2*NV,rpc); rlu_ok=1; }
          /* Newton simplificado (solve_collocation_system) */
          T Wv[3][NV], Fv[3][NV], Zt[3][NV]; double dold=-1; rate=-1; nit=0; int ok=0;
          for(int q=0;q<3;q++) for(int i=0;i<NV;i++){ double a=0; for(int r=0;r<3;r++) a+=TI[q][r]*(double)Zs[r][i]; Wv[q][i]=(T)a; Zt[q][i]=Zs[q][i]; }
          for(int k=0;k<6;k++){ nit=k+1;
            int fin=1; for(int q=0;q<3;q++){ for(int i=0;i<NV;i++) tmp[i]=y[i]+Zt[q][i]; rhs((T)(t+h*CC[q]),tmp,Fv[q],p); for(int i=0;i<NV;i++) if(!(Fv[q][i]==Fv[q][i])||fabs((double)Fv[q][i])>1e300) fin=0; }
            nf+=3; if(!fin) break;
            T br[NV], bc[2*NV];
            for(int i=0;i<NV;i++){ double fr=0,fc1=0,fc2=0; for(int q=0;q<3;q++){ fr+=TI[0][q]*(double)Fv[q][i]; fc1+=TI[1][q]*(double)Fv[q][i]; fc2+=TI[2][q]*(double)Fv[q][i]; }
              br[i]=(T)(fr-MUR/h*(double)Wv[0][i]);
              /* (fc1 + i fc2) - (MUCa + i MUCb)/h * (W1 + i W2) */
              bc[i]=(T)(fc1-(MUCa*(double)Wv[1][i]-MUCb*(double)Wv[2][i])/h); bc[i+NV]=(T)(fc2-(MUCa*(double)Wv[2][i]+MUCb*(double)Wv[1][i])/h); }
            sol_n(RLr,NV,rpr,br); sol_n(RLc,2*NV,rpc,bc);
            double dn=0; for(int i=0;i<NV;i++){ double sc=atol+fabs((double)y[i])*rtol; dn+=pow((double)br[i]/sc,2)+pow((double)bc[i]/sc,2)+pow((double)bc[i+NV]/sc,2); } dn=sqrt(dn/(3*NV));
            if(dold>=0) rate=dn/dold;
            if(rate>=0 && (rate>=1 || pow(rate,6-k)/(1-rate)*dn>ntol)) break;
            for(int i=0;i<NV;i++){ Wv[0][i]+=br[i]; Wv[1][i]+=bc[i]; Wv[2][i]+=bc[i+NV]; }
            for(int q=0;q<3;q++) for(int i=0;i<NV;i++){ double a=0; for(int r=0;r<3;r++) a+=TT[q][r]*(double)Wv[r][i]; Zt[q][i]=(T)a; }
            if(dn==0 || (rate>=0 && rate/(1-rate)*dn<ntol)){ ok=1; break; }
            dold=dn; }
          for(int q=0;q<3;q++) for(int i=0;i<NV;i++) Zs[q][i]=Zt[q][i];
          conv=ok;
          if(!conv){ if(rj_cur) break;
            jac_exacto((T)t,y,p,J); { int malo_=0; for(int i_=0;i_<NV;i_++) for(int j_=0;j_<NV;j_++) if(!(fabs((double)J[i_][j_])<1e300)) malo_=1; if(malo_){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
              tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)K[0][i])/d); }
            nf+=NV; } else nf+=1; } rj_cur=1; rlu_ok=0; } }
        if(!conv){ h*=0.5; rlu_ok=0; nrej++; continue; }
        /* error (Hairer) */
        T er[NV]; double en=0;
        for(int i=0;i<NV;i++){ yn[i]=y[i]+Zs[2][i]; double ze=0; for(int q=0;q<3;q++) ze+=EE[q]*(double)Zs[q][i]; f0[i]=(T)(ze/h); er[i]=K[0][i]+f0[i]; }
        sol_n(RLr,NV,rpr,er);
        for(int i=0;i<NV;i++){ double sc=atol+fmax(fabs((double)y[i]),fabs((double)yn[i]))*rtol; en+=pow((double)er[i]/sc,2);} en=sqrt(en/NV);
        double seg=0.9*13.0/(12.0+nit);
        if(rej && en>1){ for(int i=0;i<NV;i++) tmp[i]=y[i]+er[i]; rhs((T)t,tmp,k1,p); nf++; for(int i=0;i<NV;i++) er[i]=k1[i]+f0[i]; sol_n(RLr,NV,rpr,er);
          en=0; for(int i=0;i<NV;i++){ double sc=atol+fmax(fabs((double)y[i]),fabs((double)yn[i]))*rtol; en+=pow((double)er[i]/sc,2);} en=sqrt(en/NV); }
        if(!(en==en)) en=1e10;
        double mult=(rh_prev>0&&ren_old>0&&en>0)? h/rh_prev*pow(ren_old/en,0.25):1.0; double fpred=(en>0)?fmin(1.0,mult)*pow(en,-0.25):10.0;
        if(en>1){ h*=fmax(0.2,seg*fpred); rlu_ok=0; rej=1; nrej++; continue; }
        /* aceptado */
        int recj=(nit>2 && rate>1e-3); double fac=fmin(10.0,seg*fpred);
        if(!recj && fac<1.2) fac=1; else rlu_ok=0;
        for(int i=0;i<NV;i++){ ry_old[i]=y[i]; for(int k=0;k<3;k++){ double a=0; for(int q=0;q<3;q++) a+=(double)Zs[q][i]*PP[q][k]; RQ[i][k]=(T)a; } }
        rt_old=t; rh_old=h; rsol=1;
        t+=h; for(int i=0;i<NV;i++) y[i]=yn[i]; rhs((T)t,y,K[0],p); nf++; nst++;
        rh_prev=h; ren_old=en; double hpaso=h; h*=fac; rej=0;
        if(fac!=1) rlu_ok=0;
        if(recj){ jac_exacto((T)t,y,p,J); { int malo_=0; for(int i_=0;i_<NV;i_++) for(int j_=0;j_<NV;j_++) if(!(fabs((double)J[i_][j_])<1e300)) malo_=1; if(malo_){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
            tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)K[0][i])/d); }
          nf+=NV; } else nf+=1; } rj_cur=1; rlu_ok=0; } else rj_cur=0;
        if(prueba){ i_pasos++;
          if(i_pasos>=8){ double rate_i=(double)(nf-i_nf0)/fmax(t-i_t0,1e-300); prueba=0;
            if(rate_i>=rate_e){ metodo=0; rig=0; chl=0; cambio++; bloq_pr=nst+lock_pr; if(lock_pr<100000) lock_pr*=4; e_nf0=nf; e_t0=t; e_st0=nst; }
            else { double big=1e9; int cl; px_decidir(&E,big,&uno,&uno,&cl); } } }
        else if(modo==1){ double nj=0; for(int i=0;i<NV;i++){ double r=0; for(int j=0;j<NV;j++) r+=fabs((double)J[i][j]); if(r>nj) nj=r; }
          double conf=1.0; int cl; if(px_decidir(&E,hpaso*nj/6.1,&uno,&conf,&cl)==-1){ metodo=0; rig=0; cambio++; e_nf0=nf; e_t0=t; e_st0=nst; chl=0; } }
        break; }
    } else { /* ---------- ROS2 (implicito) ---------- */
      const double gm=1.0+1.0/sqrt(2.0);
      for(int i=0;i<NV;i++) f0[i]=K[0][i];
      jac_exacto((T)t,y,p,J); { int malo_=0; for(int i_=0;i_<NV;i_++) for(int j_=0;j_<NV;j_++) if(!(fabs((double)J[i_][j_])<1e300)) malo_=1; if(malo_){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
        tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)f0[i])/d); }
      nf+=NV; } else nf+=1; }
      for(int i=0;i<NV;i++) for(int j=0;j<NV;j++) W[i][j]=(T)((i==j?1.0:0.0)-gm*h*(double)J[i][j]);
      for(int c=0;c<NV;c++){ int pm=c; for(int r=c+1;r<NV;r++) if(fabs((double)W[r][c])>fabs((double)W[pm][c])) pm=r; piv[c]=pm;
        if(pm!=c) for(int k=0;k<NV;k++){ T tt=W[c][k]; W[c][k]=W[pm][k]; W[pm][k]=tt; }
        for(int r=c+1;r<NV;r++){ T m=W[r][c]/W[c][c]; W[r][c]=m; for(int k=c+1;k<NV;k++) W[r][k]-=m*W[c][k]; } }
      /* k1 = W^-1 f0 */
      for(int i=0;i<NV;i++) k1[i]=f0[i];
      for(int c=0;c<NV;c++){ if(piv[c]!=c){T tt=k1[c];k1[c]=k1[piv[c]];k1[piv[c]]=tt;} for(int r=c+1;r<NV;r++) k1[r]-=W[r][c]*k1[c]; }
      for(int r=NV-1;r>=0;r--){ T a=k1[r]; for(int k=r+1;k<NV;k++) a-=W[r][k]*k1[k]; k1[r]=a/W[r][r]; }
      for(int i=0;i<NV;i++) tmp[i]=y[i]+(T)h*k1[i];
      rhs((T)(t+h),tmp,k2,p); nf++;
      for(int i=0;i<NV;i++) k2[i]=k2[i]-(T)2*k1[i];
      for(int c=0;c<NV;c++){ if(piv[c]!=c){T tt=k2[c];k2[c]=k2[piv[c]];k2[piv[c]]=tt;} for(int r=c+1;r<NV;r++) k2[r]-=W[r][c]*k2[c]; }
      for(int r=NV-1;r>=0;r--){ T a=k2[r]; for(int k=r+1;k<NV;k++) a-=W[r][k]*k2[k]; k2[r]=a/W[r][r]; }
      double s=0; for(int i=0;i<NV;i++){ yn[i]=y[i]+(T)(1.5*h)*k1[i]+(T)(.5*h)*k2[i]; double e=.5*h*((double)k1[i]+(double)k2[i]);
        double sc=atol+fmax(fabs((double)y[i]),fabs((double)yn[i]))*rtol; s+=pow(e/sc,2);}
      double en=sqrt(s/NV); if(!(en==en)) en=1e10;
      if(en<=1){ t+=h; for(int i=0;i<NV;i++) y[i]=yn[i]; rhs((T)t,y,K[0],p); nf++; nst++;
        double fac=en==0?5:fmin(5.,.9*pow(en,-.5)); if(rej) fac=fmin(1.,fac); h*=fac; rej=0; }
      else { h*=fmax(.2,.9*pow(en,-.5)); nrej++; rej=1; }
    }
  }
  for(int i=0;i<NV;i++) Yout[(long long)s*NV+i]=y[i];
  st[4*s]=nf; st[4*s+1]=nst; st[4*s+2]=(t<t1 && !fin_pk)?-1:metodo; st[4*s+3]=cambio;   /* cambios de motor hechos por el nucleo PX */
}
