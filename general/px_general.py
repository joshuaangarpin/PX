"""PX v4.4 GENERAL — (v4.4: prueba por coste del implicito, elegida en la muestra) — (v4.3: umbral de rigidez elegido por problema en la muestra) — (v4.2: motor RADAU IIA orden 5 en la tarjeta; detector de rigidez con regla de Hairer y umbral medido 3.0) — cualquier ecuacion, motor explicito E implicito dentro de la tarjeta, la PX decide por sistema.
Modelo 'ensemble': S sistemas independientes (cada uno con sus parametros); cada hilo de la tarjeta resuelve UN sistema
de principio a fin, sin volver al procesador (como DiffEqGPU de Julia).
Motores en el MISMO nucleo C:
  - DOP853 (explicito, orden 8) con detector de rigidez de Hairer (h*lambda > 6.1 durante 3 pasos aceptados (medido: 15 era demasiado prudente))
  - ROS2 (Rosenbrock, orden 2) y EXT3 (Euler linealmente implicito extrapolado 1-2-3, orden 3, verificado numericamente)
    ambos con Jacobiano numerico y LU con pivoteo dentro del hilo
Modos: 0 = solo explicito, 2 = solo implicito ROS2 (orden 2), 3 = solo implicito EXT3 (orden 3), 1 = PX: empieza explicito y CADA SISTEMA pasa solo al implicito si es rigido.
Recursos PX en el procesador: precision (7/16 cifras por residuo), colchon autocalibrado en una muestra.
Backends: 'GPU' (CuPy/NVRTC) o 'CPUC' (el mismo C compilado con g++, solo para verificar en Linux)."""
import os, sys, time, json, ctypes, subprocess, hashlib, re
import numpy as np
from scipy.integrate._ivp import dop853_coefficients as C

PLANTILLA = r'''
#ifndef PX_IMP
#define PX_IMP 3
#endif
#define NV @NV@
#define NP @NP@
typedef @T@ T;
__device__ __forceinline__ void rhs(T t, const T* y, T* dy, const T* p){ (void)t; @RHS@ }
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
      for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
        tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)f0[i])/d); }
      nf+=NV;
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
      if(!rj_ok){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
          tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)K[0][i])/d); }
        nf+=NV; rj_ok=1; rj_cur=1; rlu_ok=0; }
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
            for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
              tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)K[0][i])/d); }
            nf+=NV; rj_cur=1; rlu_ok=0; } }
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
        if(recj){ for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
            tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)K[0][i])/d); }
          nf+=NV; rj_cur=1; rlu_ok=0; } else rj_cur=0;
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
      for(int j=0;j<NV;j++){ for(int i=0;i<NV;i++) tmp[i]=y[i]; double d=sqrt(2.2e-16)*fmax(fabs((double)y[j]),1e-5); if(sizeof(T)==4) d=sqrt(1.2e-7)*fmax(fabs((double)y[j]),1e-3);
        tmp[j]=y[j]+(T)d; rhs((T)t,tmp,k1,p); for(int i=0;i<NV;i++) J[i][j]=(T)(((double)k1[i]-(double)f0[i])/d); }
      nf+=NV;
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
'''
HLX = float(os.environ.get('PXG_HL', '3.0'))
PRX = int(os.environ.get('PXG_PRUEBA', '0'))   # v4.4: prueba por coste del implicito (la PX la activa por problema si la muestra dice que conviene)   # umbral de rigidez por defecto (medido); la PX puede elegir otro por problema
AM = np.zeros((13, 13)); AM[:12, :12] = C.A[:12, :12]

NUCLEO = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'px_nucleo.h')).read()
LINEA_RHS = "__device__ __forceinline__ void rhs(T t, const T* y, T* dy, const T* p){ (void)t; @RHS@ }"
def fuente(pb, T, cuda=True):
    """genera el C del problema (el MISMO texto sirve para la tarjeta y para C99 en el procesador).
    Si la ecuacion depende del tiempo (DEPENDE_T) se AUTONOMIZA: t pasa a ser una variable mas (dt/dt = 1);
    asi el Jacobiano numerico incluye df/dt y los motores implicitos tratan el tiempo exactamente."""
    assert LINEA_RHS in PLANTILLA
    cab = ('#define PX_FN __device__ __forceinline__\n#define PX_GLOBAL extern "C" __global__\n' if cuda else
           '#include <math.h>\n#define PX_FN static inline\n#define PX_GLOBAL\n#define __device__\n#define __forceinline__ inline\n'
           'typedef struct {int x;} d3; static d3 blockIdx, threadIdx, blockDim={128};\n')
    nv = pb['NV']
    if pb.get('DEPENDE_T'):
        rhs = ('__device__ __forceinline__ void rhs_u(T t, const T* y, T* dy, const T* p){ '+pb['RHS']+' }\n'
               '__device__ __forceinline__ void rhs(T t, const T* y, T* dy, const T* p){ (void)t; rhs_u(y[%d], y, dy, p); dy[%d]=(T)1; }' % (nv, nv))
        nv += 1
    else: rhs = LINEA_RHS.replace('@RHS@', pb['RHS'])
    plantilla = PLANTILLA
    if pb.get('JAC') and os.environ.get('PXG_JAC', '1') == '1':
        # PXL: derivada EXACTA (Jacobiano) en vez de aproximarla evaluando la ecuacion NV veces. Cuenta como 1 evaluacion.
        patron = re.compile(r'for\(int j=0;j<NV;j\+\+\)\{ for\(int i=0;i<NV;i\+\+\) tmp\[i\]=y\[i\]; double d=.*?/d\); \}\s*nf\+=NV;', re.S)
        # si la derivada exacta da un valor no finito (p. ej. sqrt(0)), ese paso usa la aproximada: nunca peor que antes
        plantilla, n = patron.subn(lambda m: ('jac_exacto((T)t,y,p,J); { int malo_=0; for(int i_=0;i_<NV;i_++) for(int j_=0;j_<NV;j_++)'
                                              ' if(!(fabs((double)J[i_][j_])<1e300)) malo_=1; if(malo_){ ' + m.group(0) + ' } else nf+=1; }'), plantilla)
        assert n == 5, n
        rhs = rhs+'\n'+pb['JAC']
    nsw = int(pb.get('NSW', 0)) if os.environ.get('PXG_QUIEBRES', '1') == '1' else 0
    npk = int(pb.get('NPK', 0))
    rhs = rhs+'\n#define NPK %d\n#define PKV %d\n#define PKPARA %d\n#define PKVOL %d\n#define PKREP %r\n' % (npk, pb.get('PKV', 0), pb.get('PKPARA', 0), pb.get('PKVOL', -1), float(pb.get('PKREP', 1e-6)))
    rhs = rhs+'\n#define SW_RESTAURA %s\n' % os.environ.get('PXG_SWR','0')+'#define NSW %d\n' % nsw + (pb['SW'] if nsw else '')
    src = plantilla.replace(LINEA_RHS, rhs).replace('@NV@', str(nv)).replace('@NP@', str(pb['NP'])).replace('@T@', T)
    imp = int(os.environ.get('PXG_IMP', '3'))   # motor implicito de la PX: 1 = EXT3, 3 = RADAU IIA
    return cab+'#define PX_IMP %d\n' % imp+NUCLEO+src

def extender(pb, Y0, t0):
    """con tiempo autonomizado, el estado lleva t como ultima columna"""
    return np.c_[Y0, np.full(len(Y0), t0)] if pb.get('DEPENDE_T') else Y0

class GPU:
    nombre = 'GPU'
    def __init__(self):
        import cupy as cp; self.cp = cp; self.cache = {}
    def resolver(self, pb, dt, Y0, P, t0, t1, rtol, atol, modo, maxpasos=200000, hl=None, pr=None, h0=None):
        cp = self.cp; T = 'float' if dt == np.float32 else 'double'; k = (id(pb), T, os.environ.get('PXG_IMP', '3'), os.environ.get('PXG_JAC', '1')); nv = pb['NV']
        if k not in self.cache:
            m = cp.RawModule(code=fuente(pb, T), options=('-std=c++11',))
            self.cache[k] = (m.get_function('resolver'), [cp.asarray(x) for x in (AM.ravel(), C.B, C.E5, C.E3)])
        f, co = self.cache[k]; Ye = extender(pb, Y0, t0); S = Ye.shape[0]
        y0 = cp.asarray(Ye, dt); p = cp.asarray(P, dt); yo = cp.zeros_like(y0); st = cp.zeros(4*S, cp.int32); npk = int(pb.get('NPK', 0))
        pk = cp.zeros(max(1, S*(3+4*npk)), cp.float64)
        rt = cp.asarray(np.broadcast_to(np.asarray(rtol, np.float64), (S,)).copy())
        f(((S+127)//128,), (128,), (np.int32(S), y0, p, np.float64(t0), np.float64(t1), rt, np.float64(1e-3 if atol is None else atol), np.float64(HLX if hl is None else hl), np.int32(PRX if pr is None else pr), np.float64(1.0 if h0 is None else h0),
                                     np.int32(modo), np.int32(maxpasos), *co, yo, st, pk))
        cp.cuda.Stream.null.synchronize(); self.paquetes = cp.asnumpy(pk).reshape(S, 3+4*npk) if npk else None
        return cp.asnumpy(yo).astype(np.float64)[:, :nv], cp.asnumpy(st).reshape(S, 4)

class CPUC:
    """el MISMO texto C compilado como C99 PURO en el procesador (gcc -std=c99): un hilo de la tarjeta = una vuelta del bucle"""
    nombre = 'CPUC'
    def __init__(self): self.cache = {}
    def resolver(self, pb, dt, Y0, P, t0, t1, rtol, atol, modo, maxpasos=200000, hl=None, pr=None, h0=None):
        T = 'float' if dt == np.float32 else 'double'; nv = pb['NV']; src = fuente(pb, T, cuda=False)+r'''
void drv(int S,const T* Y0,const T* P,double t0,double t1,const double* RT,double atolf,double hlim,int pron,double h0f,int modo,int mp,const double*A,const double*B,const double*E5,const double*E3,T*Yo,int*st,double*PK){
  for(int s=0;s<S;s++){ blockIdx.x=s/128; threadIdx.x=s%128; resolver(S,Y0,P,t0,t1,RT,atolf,hlim,pron,h0f,modo,mp,A,B,E5,E3,Yo,st,PK);} }'''
        h = hashlib.md5(src.encode()).hexdigest()[:12]; so = f'/tmp/pxg_{h}.so'
        if not os.path.exists(so):
            open(f'/tmp/pxg_{h}.c', 'w').write(src)
            subprocess.check_call(['gcc', '-std=c99', '-O2', '-shared', '-fPIC', '-o', so, f'/tmp/pxg_{h}.c', '-lm'])
        lib = ctypes.CDLL(so); Ye = extender(pb, Y0, t0); S = Ye.shape[0]
        y0 = np.ascontiguousarray(Ye, dt); p = np.ascontiguousarray(P, dt); yo = np.zeros_like(y0); st = np.zeros(4*S, np.int32)
        npk = int(pb.get('NPK', 0)); pk = np.zeros(max(1, S*(3+4*npk)), np.float64)
        co = [np.ascontiguousarray(x, np.float64) for x in (AM.ravel(), C.B, C.E5, C.E3)]
        Pt = lambda a: ctypes.c_void_p(a.ctypes.data); d = ctypes.c_double
        rt = np.ascontiguousarray(np.broadcast_to(np.asarray(rtol, np.float64), (S,)))
        lib.drv(ctypes.c_int(S), Pt(y0), Pt(p), d(t0), d(t1), Pt(rt), d(1e-3 if atol is None else atol), d(HLX if hl is None else hl), ctypes.c_int(PRX if pr is None else pr), d(1.0 if h0 is None else h0), ctypes.c_int(modo), ctypes.c_int(maxpasos),
                *[Pt(x) for x in co], Pt(yo), Pt(st), Pt(pk))
        self.paquetes = pk.reshape(S, 3+4*npk) if npk else None
        return yo.astype(np.float64)[:, :nv], st.reshape(S, 4)

def referencia(pb, Y0, P):
    from scipy.integrate import solve_ivp
    out = []
    for y, p in zip(Y0, P):
        s = solve_ivp(lambda t, z: pb['RHS_PY'](t, z, p), (pb['T0'], pb['T1']), y, method='Radau', rtol=1e-12, atol=1e-14)
        out.append(s.y[:, -1])
    return np.array(out)

def error(Y, R, piso=1e-6): return float(np.sqrt(np.mean(((Y-R)/(np.abs(R)+piso))**2, 1)).max())   # peor sistema, error relativo (piso: ver tolerancia_absoluta)
def escala(R, piso=1e-6):
    """v4.5 (decision de Josh, 20 oct: opcion A): el error se mide frente al TAMANO NORMAL de cada variable (como SciPy y los demas),
    no frente al valor de ese instante: un resultado que cae cerca de cero (p. ej. 0,002) ya no infla el error relativo.
    Tamano normal = mediana de |valor| de esa variable en la referencia; nunca menos que el piso de antes."""
    return np.maximum(np.median(np.abs(R), 0), piso)

MEMO = 'pxg_memoria_v45.json'   # v4.4: memoria nueva (guarda tambien si conviene la prueba por coste)
def memo_lee():
    try: return json.load(open(MEMO))
    except Exception: return {}
def memo_guarda(m):
    # revision de codigo (20 oct): antes se escribia encima del archivo directamente. Si el programa se cortaba a mitad,
    # el archivo quedaba roto y la PX olvidaba TODO sin avisar; y si dos PX corrian a la vez, una borraba lo aprendido por la otra.
    # Ahora: junta con lo que haya en el disco, escribe a un archivo temporal y lo cambia de golpe (os.replace).
    try:
        d = memo_lee(); d.update(m); tmp = MEMO+'.tmp'
        with open(tmp, 'w') as f: json.dump(d, f)
        os.replace(tmp, MEMO)
    except Exception as ex: print('aviso: no se pudo guardar la memoria:', ex, flush=True)

def px(be, pb, Y0, P, tol, log, nombre='?', cuenta=None):
    """PX general v4.1 — 'a la par de los mejores, con capacidad de mejorar si hace falta':
      1. corre DIRECTAMENTE con el colchon recordado (1.0 la primera vez): sin corridas de prueba previas;
      2. Reviewer: compara una muestra de 32 sistemas con una referencia interna 10x mas estricta;
      3. si queda DENTRO, termina; si no, repite MAS ESTRICTO solo lo necesario (objetivo: 50% de lo pedido);
      4. guarda el colchon aprendido para la proxima vez (memoria por problema y tolerancia).
    Precision: 7 cifras solo si la muestra lo permite; el sistema que se atasca en 7 cifras se repite solo en 16."""
    S = Y0.shape[0]; m = min(32, S); i = np.linspace(0, S-1, m).astype(int); T0, T1 = pb['T0'], pb['T1']
    # v4.5 (20 oct, medido con LI-1 en tu tarjeta): el Reviewer miraba solo 32 sistemas repartidos por NUMERO de sistema.
    # En LI-1 un 2 % de los sistemas (k cerca de 1,03-1,05) tenia 66 veces el error pedido y la muestra no los vio: dijo DENTRO.
    # Ahora la muestra del Reviewer es mas grande (hasta 256, ~1-2 % de coste) y se reparte por los PARAMETROS del problema
    # (ordenando los sistemas por sus parametros), para cubrir todo el rango de k y no solo el orden en que estan guardados.
    mv = min(S, max(m, min(256, S//64)))
    NPr = int(pb.get('NP') or 0)
    if NPr > 0 and S > mv:
        Pn = P[:, :NPr]; Pn = (Pn-Pn.min(0))/(np.ptp(Pn, 0)+1e-300)
        orden = np.lexsort(Pn.T[::-1]) if NPr > 1 else np.argsort(Pn[:, 0], kind='stable')
        iv = np.unique(orden[np.linspace(0, S-1, mv).astype(int)])
    else: iv = np.unique(np.linspace(0, S-1, mv).astype(int))
    mv = len(iv)
    REF_MIN = 1e-13     # v4.5: por debajo de esto la referencia de 16 cifras empeora (medido en LI-1: a 1e-13 tenia MAS error que a 1e-12)
    cuenta = cuenta if cuenta is not None else [0]
    HL = [None]; PR = [None]; H0 = [1.0]
    # v4.4: TOLERANCIA ABSOLUTA opcional (PXL: 'tolerancia_absoluta X'): una variable que tiende a cero (p. ej. la 'a' de LI-1)
    # no puede tener error RELATIVO pequeno; con X se pide |error| <= tol*|valor| + X, igual en el motor y en el Reviewer
    ATF = (pb['ATOL']/tol) if pb.get('ATOL') else None; PISO = ATF if ATF else 1e-6
    def run(dt, Ya, Pa, tl, mp=200000, hl=None, pr=None, h0=None):
        Y, st = be.resolver(pb, dt, Ya, Pa, T0, T1, tl, ATF, 1, mp, hl if hl is not None else HL[0], pr if pr is not None else PR[0],
                            h0 if h0 is not None else H0[0])
        cuenta[0] += int(st[:, 0].sum()); return Y, st
    memo = memo_lee(); clave = f'{nombre}|{tol:g}'; cush = memo.get(clave, 1.0); aprendido = clave in memo
    # v4.3: UMBRAL DE RIGIDEZ ELEGIDO POR EL PROPIO PROBLEMA. Con muchos sistemas, la PX prueba la muestra con 4 umbrales
    # seguros y se queda con el mas barato (medido: casi igual que el mejor posible; una red neuronal no lo mejoro).
    if clave+'|hl' in memo: HL[0] = memo[clave+'|hl']; PR[0] = int(memo.get(clave+'|pr', 0)); H0[0] = float(memo.get(clave+'|h0', 1.0))
    elif S >= int(os.environ.get('PXG_SMIN', '1024')):
        # v4.4: 1) 4 umbrales en la muestra (como v4.3); 2) con el mejor umbral, la PRUEBA POR COSTE se compara a tol*colchon/10
        # (lo mas exigente que se corre: la referencia interna), donde mas importa. Se queda con lo mas barato.
        costes = {}
        for h_ in (1.5, 2.0, 3.0, 4.0):
            _, s_ = run(np.float64, Y0[i], P[i], tol*cush, 200000, h_, 0)
            costes[h_] = int(s_[:, 0].sum()) + (10**12 if (s_[:, 2] < 0).any() else 0)
        HL[0] = min(costes, key=costes.get); cp_ = {}
        for pr_ in (0, 1):
            _, s_ = run(np.float64, Y0[i], P[i], tol*cush*.1, 200000, HL[0], pr_)
            cp_[pr_] = int(s_[:, 0].sum()) + (10**12 if (s_[:, 2] < 0).any() else 0)
        PR[0] = 1 if cp_[1] < .95*cp_[0] else 0      # solo si ahorra de verdad (>5%)
        # v4.4: MEMORIA DEL PASO INICIAL: con el umbral elegido, prueba arrancar con 3x y 10x el paso estimado
        ch = {1.0: costes[HL[0]]}
        for f_ in (3.0, 10.0):
            _, s_ = run(np.float64, Y0[i], P[i], tol*cush, 200000, HL[0], 0, f_)
            ch[f_] = int(s_[:, 0].sum()) + (10**12 if (s_[:, 2] < 0).any() else 0)
        H0[0] = min(ch, key=ch.get)
        if ch[H0[0]] > .98*ch[1.0]: H0[0] = 1.0      # solo si ahorra de verdad (>2%)
        memo[clave+'|hl'] = HL[0]; memo[clave+'|pr'] = PR[0]; memo[clave+'|h0'] = H0[0]; memo_guarda(memo)
        costes = {**{f'{k}': v for k, v in costes.items()}, **{f'prueba{k}': v for k, v in cp_.items()}, **{f'h0x{k:g}': v for k, v in ch.items()}}
        log.append(f'umbral_rigidez={HL[0]} prueba_por_coste={PR[0]} paso_inicial_x{H0[0]:g} (muestra: ' + ' '.join(f'{k}:{v//m}' for k, v in costes.items()) + ')')
    rung = np.float64
    if tol >= 1e-4:                                                        # 7 cifras: solo tolerancias flojas (medido)
        a0_, sa0 = run(np.float64, Y0[i], P[i], tol*1e-1)
        if tol*cush >= 1e-5:   # v4.3: 7 cifras no pueden con tolerancias mas finas; y la prueba tiene presupuesto (3x los pasos de la referencia)
            b32, s32 = run(np.float32, Y0[i], P[i], tol*cush, 3*int(sa0[:, 1].max())+50)
        else: b32, s32 = a0_, -np.ones_like(sa0)
        if (s32[:, 2] >= 0).all() and error(b32, a0_, PISO) <= .5*tol: rung = np.float32
    def completa(c):
        """UNA sola corrida: los S sistemas a tol*c + la muestra de 32 a tol*c/10 (referencia interna) en paralelo"""
        if rung == np.float32:
            Y, st = run(np.float32, Y0, P, tol*c); mal = st[:, 2] < 0
            if mal.any(): Y2, st2 = run(np.float64, Y0[mal], P[mal], tol*c); Y[mal] = Y2; st[mal] = st2
            a, sa = run(np.float64, Y0[iv], P[iv], max(tol*c*1e-1, REF_MIN))
            log.append(f'subieron_a_16_cifras={mal.sum()}/{S}')
            return Y, st, a, sa
        Yx, stx = run(np.float64, np.r_[Y0, Y0[iv]], np.r_[P, P[iv]], np.r_[np.full(S, tol*c), np.full(mv, max(tol*c*1e-1, REF_MIN))])
        return Yx[:S], stx[:S], Yx[S:], stx[S:]
    cmin = 10*REF_MIN/tol                                                  # colchon mas fino que todavia se puede comprobar
    cush = max(cush, cmin)
    Y, st, a, sa = completa(cush); okr = sa[:, 2] >= 0
    # v4.5: el REVIEWER decide con la medida ESTRICTA (frente al valor de cada instante), aunque los resultados se informen con la
    # opcion A (frente al tamano normal de cada variable). Medido el 20 oct con 4 096 sistemas: si el Reviewer usa la opcion A, la
    # muestra deja pasar sistemas que no ve (Van der Pol 1e-8: 3,3 veces lo pedido; Prothero 1e-4: 15 veces). La medida estricta
    # sobre la muestra deja el margen que cubre a los sistemas que la muestra no ve (todos <= 0,90 con la opcion A).
    ESC = PISO
    d = error(Y[iv][okr], a[okr], ESC) if okr.any() else float('nan'); rep = 0; limite = False
    while okr.all() and d > tol and rep < 2:                               # mejorar SOLO si hace falta
        if cush <= cmin*1.0001: limite = True; break                       # ya no se puede comprobar mas fino en 16 cifras
        cush = max(cush*float(np.clip(.5*tol/d, 1e-3, .9)), cmin); rep += 1
        Y, st, a, sa = completa(cush); okr = sa[:, 2] >= 0; d = error(Y[iv][okr], a[okr], ESC)
    if okr.all() and d > tol and cush <= cmin*1.0001: limite = True
    if not okr.all(): dic = 'INDETERMINADO(referencia interna incompleta)'
    elif d <= tol: dic = 'DENTRO'
    elif limite: dic = 'LIMITE_16_CIFRAS'      # honesto: con 16 cifras no se puede comprobar esta tolerancia en este problema
    else: dic = 'INDETERMINADO' if d <= 3*tol else 'FUERA'
    if okr.all() and d <= tol:                                              # aprender: la proxima vez arranca con este colchon,
        memo = {**memo_lee(), **{k: v for k, v in memo.items() if k.endswith(('|hl', '|pr', '|h0', '|prev', '|tope'))}}
        # afloja poco y solo si sobro mucho margen; v4.4: si al aflojar el error paso del 50% de lo pedido, vuelve al colchon
        # anterior y ya no afloja mas (el error no crece en linea recta con el colchon: medido en Prothero 1e-4, 0.23 -> 0.73)
        if rep > 0 and aprendido: nuevo = memo.get(clave+'|prev', cush); memo[clave+'|tope'] = 1   # un colchon RECORDADO tuvo que repetirse: vuelve al ultimo que funciono sin repetir y no afloja mas
        elif d > .5*tol and clave+'|prev' in memo: nuevo = memo[clave+'|prev']; memo[clave+'|tope'] = 1
        else: nuevo = cush*(1.25 if d < .25*tol and not memo.get(clave+'|tope') else 1.0)
        memo[clave+'|prev'] = cush; memo[clave] = float(np.clip(nuevo, 1e-3, 30.))
        memo_guarda(memo)
    log.append(f'precision={"7" if rung == np.float32 else "16"} colchon={cush:.3f} {"(recordado)" if aprendido else "(nuevo)"} repeticiones={rep} '
               f'terminan_implicito={(st[:,2]>=1).sum()}/{S} cambios_de_motor={st[:,3].sum()} reviewer={d:.1e} ({mv} sistemas) {dic}')
    return Y, st, dic

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from problemas import PROBLEMAS
    try: be = GPU(); dev = be.cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception as ex: be = CPUC(); dev = 'CPU (verificacion)'; print('sin tarjeta:', ex)
    print('Dispositivo:', dev, flush=True)
    S = int(os.environ.get('PXG_S', '20000' if be.nombre == 'GPU' else '256'))
    out = open('pxg_res.csv', 'a')
    print('columnas: problema,sistemas,tol,modo,error_peor_sistema_vs_SciPy,evaluaciones_TOTALES_por_sistema(incluye calibracion),implicitos,no_terminaron,segundos,dictamen,hora_fin', flush=True)
    for nombre, pb in PROBLEMAS.items():
        Y0 = pb['y0'](S); P = pb['params'](S); idx = np.linspace(0, S-1, 32).astype(int)
        fn = f'pxg_ref_{nombre}_{S}.npy'
        if os.path.exists(fn): R = np.load(fn)
        else: print(f'referencia SciPy Radau 1e-12 ({nombre}, 32 sistemas)...', flush=True); R = referencia(pb, Y0[idx], P[idx]); np.save(fn, R)
        be.resolver(pb, np.float64, Y0[:8], P[:8], pb['T0'], pb['T1'], 1e-3, 1e-6, 1); be.resolver(pb, np.float32, Y0[:8], P[:8], pb['T0'], pb['T1'], 1e-3, 1e-6, 1)
        for tol in (1e-4, 1e-6, 1e-8):
            modos = ((0, 'explicito'), (3, 'implicito_EXT3'), (4, 'implicito_RADAU'), (1, 'PX'))
            if os.environ.get('PXG_SOLO'): modos = ((1, 'PX'),)
            for modo, etq in modos:
                log = []; t0 = time.perf_counter()
                cuenta = [0]
                if etq == 'PX': Y, st, dic = px(be, pb, Y0, P, tol, log, nombre, cuenta)
                else: Y, st = be.resolver(pb, np.float64, Y0, P, pb['T0'], pb['T1'], tol, tol*1e-3, modo, 50000); dic = '-'; cuenta[0] = int(st[:, 0].sum())
                sec = time.perf_counter()-t0; ok = st[:, 2] >= 0
                e = error(Y[idx][ok[idx]], R[ok[idx]], escala(R)) if ok[idx].any() else float('nan')   # v4.5: opcion A
                linea = f'{nombre},{S},{tol:g},{etq},{e:.2e},{cuenta[0]/S:.0f},{(st[:,2]>=1).sum()},{(~ok).sum()},{sec:.3f},{dic},{time.strftime("%H:%M:%S")}'
                print(linea+('  | '+' | '.join(log) if log else ''), flush=True); out.write(linea+'\n'); out.flush()

if __name__ == '__main__': main()
