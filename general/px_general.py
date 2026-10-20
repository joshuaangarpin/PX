"""PX v4 GENERAL — cualquier ecuacion, motor explicito E implicito dentro de la tarjeta, la PX decide por sistema.
Modelo 'ensemble': S sistemas independientes (cada uno con sus parametros); cada hilo de la tarjeta resuelve UN sistema
de principio a fin, sin volver al procesador (como DiffEqGPU de Julia).
Motores en el MISMO nucleo C:
  - DOP853 (explicito, orden 8) con detector de rigidez de Hairer (h*lambda > 6.1 durante 3 pasos aceptados (medido: 15 era demasiado prudente))
  - ROS2 (Rosenbrock, orden 2) y EXT3 (Euler linealmente implicito extrapolado 1-2-3, orden 3, verificado numericamente)
    ambos con Jacobiano numerico y LU con pivoteo dentro del hilo
Modos: 0 = solo explicito, 2 = solo implicito ROS2 (orden 2), 3 = solo implicito EXT3 (orden 3), 1 = PX: empieza explicito y CADA SISTEMA pasa solo al implicito si es rigido.
Recursos PX en el procesador: precision (7/16 cifras por residuo), colchon autocalibrado en una muestra.
Backends: 'GPU' (CuPy/NVRTC) o 'CPUC' (el mismo C compilado con g++, solo para verificar en Linux)."""
import os, sys, time, json, ctypes, subprocess, hashlib
import numpy as np
from scipy.integrate._ivp import dop853_coefficients as C

PLANTILLA = r'''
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
__device__ T rmsn(const T* e){ double s=0; for(int i=0;i<NV;i++) s+=(double)e[i]*(double)e[i]; return (T)sqrt(s/NV); }
PX_GLOBAL void resolver(int S, const T* Y0, const T* P, double t0, double t1, const double* RT, double atolf,
    int modo, int maxpasos, const double* A, const double* Bv, const double* E5, const double* E3, T* Yout, int* st){
  int s=blockIdx.x*blockDim.x+threadIdx.x; if(s>=S) return;
  const double rtol=RT[s], atol=RT[s]*atolf;   /* tolerancia PROPIA de cada sistema */
  T X[3][3][NV];
  T y[NV], yn[NV], K[13][NV], tmp[NV], ys11[NV], J[NV][NV], W[NV][NV], k1[NV], k2[NV], f0[NV]; int piv[NV];
  const T* p=P+(long long)s*NP; for(int i=0;i<NV;i++) y[i]=Y0[(long long)s*NV+i];
  double t=t0; int metodo=(modo==2)?2:((modo==3)?1:0), nst=0, nrej=0, nf=0, rig=0, cambio=0;
  rhs((T)t,y,K[0],p); nf++;
  /* paso inicial (Hairer) */
  double h=1e-6*(t1-t0); { double d0=0,d1=0; for(int i=0;i<NV;i++){ double sc=atol+fabs((double)y[i])*rtol; d0+=pow((double)y[i]/sc,2); d1+=pow((double)K[0][i]/sc,2);} d0=sqrt(d0/NV); d1=sqrt(d1/NV);
    if(d0>1e-5&&d1>1e-5){ h=0.01*d0/d1; }
    if(h>t1-t0){ h=t1-t0; } }
  int rej=0;
  /* NUCLEO COMUN C99 (px_nucleo.h): una clase de recurso = METODO (0 explicito, 1 implicito), bloqueo 10 pasos,
     devolucion tras 15 pasos con margen. Asi cada sistema sube al implicito Y vuelve al explicito cuando deja de ser rigido. */
  px_estado E; { double cs=1; int a0=0,a1=1,n0=metodo==2?0:metodo; px_init(&E,1,&cs,&a0,&a1,&n0,10,15,1.0); }
  double uno=1.0;
  while(t<t1 && nst<maxpasos){
    if(t+h>t1){ h=t1-t; }
    if(h<=0){ break; }
    if(metodo==0){ /* ---------- DOP853 ---------- */
      for(int st_=1;st_<12;st_++){ for(int i=0;i<NV;i++){ double a=0; for(int j=0;j<st_;j++) a+=A[st_*13+j]*(double)K[j][i]; tmp[i]=y[i]+(T)(h*a);}
        rhs((T)(t+h*0),tmp,K[st_],p); if(st_==11) for(int i=0;i<NV;i++) ys11[i]=tmp[i]; }
      for(int i=0;i<NV;i++){ double a=0; for(int j=0;j<12;j++) a+=Bv[j]*(double)K[j][i]; yn[i]=y[i]+(T)(h*a);}
      rhs((T)(t+h),yn,K[12],p); nf+=12;
      double s5=0,s3=0; for(int i=0;i<NV;i++){ double a5=0,a3=0; for(int j=0;j<13;j++){a5+=E5[j]*(double)K[j][i]; a3+=E3[j]*(double)K[j][i];}
        double sc=atol+fmax(fabs((double)y[i]),fabs((double)yn[i]))*rtol; s5+=pow(a5/sc,2); s3+=pow(a3/sc,2);}
      double en=(s5==0&&s3==0)?0:h*s5/sqrt((s5+.01*s3)*NV); if(!(en==en)) en=1e10;
      if(en<1){
        /* detector de rigidez (Hairer): h*|f(yn)-f(y11)|/|yn-y11| */
        double num=0,den=0; for(int i=0;i<NV;i++){ num+=pow((double)K[12][i]-(double)K[11][i],2); den+=pow((double)yn[i]-(double)ys11[i],2);}
        double hl=(den>0)?h*sqrt(num/den):0.0; if(hl>6.1){ rig++; } else if(rig>0) rig--;
        double fac=en==0?10:fmin(10.,.9*pow(en,-1./8)); if(rej) fac=fmin(1.,fac);
        t+=h; for(int i=0;i<NV;i++){ y[i]=yn[i]; K[0][i]=K[12][i]; } h*=fac; nst++; rej=0;
        if(modo==1){ double conf=(rig>=3)?1.0:0.0; int cl; if(px_decidir(&E,hl/6.1,&uno,&conf,&cl)==1){ metodo=1; cambio++;
          if(cambio>1 && E.N_bloqueo<100000) E.N_bloqueo*=4; /* rebote: el bloqueo crece (histeresis adaptativa) */ } }      /* la PX decide: este sistema es rigido */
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
  st[4*s]=nf; st[4*s+1]=nst; st[4*s+2]=(t<t1)?-1:metodo; st[4*s+3]=cambio;   /* cambios de motor hechos por el nucleo PX */
}
'''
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
    src = PLANTILLA.replace(LINEA_RHS, rhs).replace('@NV@', str(nv)).replace('@NP@', str(pb['NP'])).replace('@T@', T)
    return cab+NUCLEO+src

def extender(pb, Y0, t0):
    """con tiempo autonomizado, el estado lleva t como ultima columna"""
    return np.c_[Y0, np.full(len(Y0), t0)] if pb.get('DEPENDE_T') else Y0

class GPU:
    nombre = 'GPU'
    def __init__(self):
        import cupy as cp; self.cp = cp; self.cache = {}
    def resolver(self, pb, dt, Y0, P, t0, t1, rtol, atol, modo, maxpasos=200000):
        cp = self.cp; T = 'float' if dt == np.float32 else 'double'; k = (id(pb), T); nv = pb['NV']
        if k not in self.cache:
            m = cp.RawModule(code=fuente(pb, T), options=('-std=c++11',))
            self.cache[k] = (m.get_function('resolver'), [cp.asarray(x) for x in (AM.ravel(), C.B, C.E5, C.E3)])
        f, co = self.cache[k]; Ye = extender(pb, Y0, t0); S = Ye.shape[0]
        y0 = cp.asarray(Ye, dt); p = cp.asarray(P, dt); yo = cp.zeros_like(y0); st = cp.zeros(4*S, cp.int32)
        rt = cp.asarray(np.broadcast_to(np.asarray(rtol, np.float64), (S,)).copy())
        f(((S+127)//128,), (128,), (np.int32(S), y0, p, np.float64(t0), np.float64(t1), rt, np.float64(1e-3),
                                     np.int32(modo), np.int32(maxpasos), *co, yo, st))
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(yo).astype(np.float64)[:, :nv], cp.asnumpy(st).reshape(S, 4)

class CPUC:
    """el MISMO texto C compilado como C99 PURO en el procesador (gcc -std=c99): un hilo de la tarjeta = una vuelta del bucle"""
    nombre = 'CPUC'
    def __init__(self): self.cache = {}
    def resolver(self, pb, dt, Y0, P, t0, t1, rtol, atol, modo, maxpasos=200000):
        T = 'float' if dt == np.float32 else 'double'; nv = pb['NV']; src = fuente(pb, T, cuda=False)+r'''
void drv(int S,const T* Y0,const T* P,double t0,double t1,const double* RT,double atolf,int modo,int mp,const double*A,const double*B,const double*E5,const double*E3,T*Yo,int*st){
  for(int s=0;s<S;s++){ blockIdx.x=s/128; threadIdx.x=s%128; resolver(S,Y0,P,t0,t1,RT,atolf,modo,mp,A,B,E5,E3,Yo,st);} }'''
        h = hashlib.md5(src.encode()).hexdigest()[:12]; so = f'/tmp/pxg_{h}.so'
        if not os.path.exists(so):
            open(f'/tmp/pxg_{h}.c', 'w').write(src)
            subprocess.check_call(['gcc', '-std=c99', '-O2', '-shared', '-fPIC', '-o', so, f'/tmp/pxg_{h}.c', '-lm'])
        lib = ctypes.CDLL(so); Ye = extender(pb, Y0, t0); S = Ye.shape[0]
        y0 = np.ascontiguousarray(Ye, dt); p = np.ascontiguousarray(P, dt); yo = np.zeros_like(y0); st = np.zeros(4*S, np.int32)
        co = [np.ascontiguousarray(x, np.float64) for x in (AM.ravel(), C.B, C.E5, C.E3)]
        Pt = lambda a: ctypes.c_void_p(a.ctypes.data); d = ctypes.c_double
        rt = np.ascontiguousarray(np.broadcast_to(np.asarray(rtol, np.float64), (S,)))
        lib.drv(ctypes.c_int(S), Pt(y0), Pt(p), d(t0), d(t1), Pt(rt), d(1e-3), ctypes.c_int(modo), ctypes.c_int(maxpasos),
                *[Pt(x) for x in co], Pt(yo), Pt(st))
        return yo.astype(np.float64)[:, :nv], st.reshape(S, 4)

def referencia(pb, Y0, P):
    from scipy.integrate import solve_ivp
    out = []
    for y, p in zip(Y0, P):
        s = solve_ivp(lambda t, z: pb['RHS_PY'](t, z, p), (pb['T0'], pb['T1']), y, method='Radau', rtol=1e-12, atol=1e-14)
        out.append(s.y[:, -1])
    return np.array(out)

def error(Y, R): return float(np.sqrt(np.mean(((Y-R)/(np.abs(R)+1e-6))**2, 1)).max())   # peor sistema, error relativo

MEMO = 'pxg_memoria.json'
def memo_lee():
    try: return json.load(open(MEMO))
    except Exception: return {}
def memo_guarda(m):
    try: json.dump(m, open(MEMO, 'w'))
    except Exception: pass

def px(be, pb, Y0, P, tol, log, nombre='?', cuenta=None):
    """PX general v4.1 — 'a la par de los mejores, con capacidad de mejorar si hace falta':
      1. corre DIRECTAMENTE con el colchon recordado (1.0 la primera vez): sin corridas de prueba previas;
      2. Reviewer: compara una muestra de 32 sistemas con una referencia interna 10x mas estricta;
      3. si queda DENTRO, termina; si no, repite MAS ESTRICTO solo lo necesario (objetivo: 50% de lo pedido);
      4. guarda el colchon aprendido para la proxima vez (memoria por problema y tolerancia).
    Precision: 7 cifras solo si la muestra lo permite; el sistema que se atasca en 7 cifras se repite solo en 16."""
    S = Y0.shape[0]; m = min(32, S); i = np.linspace(0, S-1, m).astype(int); T0, T1 = pb['T0'], pb['T1']
    cuenta = cuenta if cuenta is not None else [0]
    def run(dt, Ya, Pa, tl, mp=200000):
        Y, st = be.resolver(pb, dt, Ya, Pa, T0, T1, tl, None, 1, mp); cuenta[0] += int(st[:, 0].sum()); return Y, st
    memo = memo_lee(); clave = f'{nombre}|{tol:g}'; cush = memo.get(clave, 1.0); aprendido = clave in memo
    rung = np.float64
    if tol >= 1e-4:                                                        # 7 cifras: solo tolerancias flojas (medido)
        a0_, _ = run(np.float64, Y0[i], P[i], tol*1e-1)
        b32, s32 = run(np.float32, Y0[i], P[i], tol*cush)
        if (s32[:, 2] >= 0).all() and error(b32, a0_) <= .5*tol: rung = np.float32
    def completa(c):
        """UNA sola corrida: los S sistemas a tol*c + la muestra de 32 a tol*c/10 (referencia interna) en paralelo"""
        if rung == np.float32:
            Y, st = run(np.float32, Y0, P, tol*c); mal = st[:, 2] < 0
            if mal.any(): Y2, st2 = run(np.float64, Y0[mal], P[mal], tol*c); Y[mal] = Y2; st[mal] = st2
            a, sa = run(np.float64, Y0[i], P[i], tol*c*1e-1)
            log.append(f'subieron_a_16_cifras={mal.sum()}/{S}')
            return Y, st, a, sa
        Yx, stx = run(np.float64, np.r_[Y0, Y0[i]], np.r_[P, P[i]], np.r_[np.full(S, tol*c), np.full(m, tol*c*1e-1)])
        return Yx[:S], stx[:S], Yx[S:], stx[S:]
    Y, st, a, sa = completa(cush); okr = sa[:, 2] >= 0
    d = error(Y[i][okr], a[okr]) if okr.any() else float('nan'); rep = 0
    while okr.all() and d > tol and rep < 2:                               # mejorar SOLO si hace falta
        cush = cush*float(np.clip(.5*tol/d, 1e-3, .9)); rep += 1
        Y, st, a, sa = completa(cush); okr = sa[:, 2] >= 0; d = error(Y[i][okr], a[okr])
    if not okr.all(): dic = 'INDETERMINADO(referencia interna incompleta)'
    else: dic = 'DENTRO' if d <= tol else ('INDETERMINADO' if d <= 3*tol else 'FUERA')
    if okr.all() and d <= tol:                                              # aprender: la proxima vez arranca con este colchon,
        memo[clave] = float(np.clip(cush*(1.25 if d < .25*tol else 1.0), 1e-3, 30.))   # afloja poco y solo si sobro mucho margen
        memo_guarda(memo)
    log.append(f'precision={"7" if rung == np.float32 else "16"} colchon={cush:.3f} {"(recordado)" if aprendido else "(nuevo)"} repeticiones={rep} '
               f'terminan_implicito={(st[:,2]>=1).sum()}/{S} cambios_de_motor={st[:,3].sum()} reviewer={d:.1e} {dic}')
    return Y, st, dic

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from problemas import PROBLEMAS
    try: be = GPU(); dev = be.cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception as ex: be = CPUC(); dev = 'CPU (verificacion)'; print('sin tarjeta:', ex)
    print('Dispositivo:', dev, flush=True)
    S = int(os.environ.get('PXG_S', '20000' if be.nombre == 'GPU' else '256'))
    out = open('pxg_res.csv', 'a')
    print('columnas: problema,sistemas,tol,modo,error_peor_sistema_vs_SciPy,evaluaciones_TOTALES_por_sistema(incluye calibracion),implicitos,no_terminaron,segundos,dictamen', flush=True)
    for nombre, pb in PROBLEMAS.items():
        Y0 = pb['y0'](S); P = pb['params'](S); idx = np.linspace(0, S-1, 32).astype(int)
        fn = f'pxg_ref_{nombre}_{S}.npy'
        if os.path.exists(fn): R = np.load(fn)
        else: print(f'referencia SciPy Radau 1e-12 ({nombre}, 32 sistemas)...', flush=True); R = referencia(pb, Y0[idx], P[idx]); np.save(fn, R)
        be.resolver(pb, np.float64, Y0[:8], P[:8], pb['T0'], pb['T1'], 1e-3, 1e-6, 1); be.resolver(pb, np.float32, Y0[:8], P[:8], pb['T0'], pb['T1'], 1e-3, 1e-6, 1)
        for tol in (1e-4, 1e-6, 1e-8):
            for modo, etq in ((0, 'explicito'), (2, 'implicito_ROS2'), (3, 'implicito_EXT3'), (1, 'PX')):
                log = []; t0 = time.perf_counter()
                cuenta = [0]
                if etq == 'PX': Y, st, dic = px(be, pb, Y0, P, tol, log, nombre, cuenta)
                else: Y, st = be.resolver(pb, np.float64, Y0, P, pb['T0'], pb['T1'], tol, tol*1e-3, modo, 50000); dic = '-'; cuenta[0] = int(st[:, 0].sum())
                sec = time.perf_counter()-t0; ok = st[:, 2] >= 0
                e = error(Y[idx][ok[idx]], R[ok[idx]]) if ok[idx].any() else float('nan')
                linea = f'{nombre},{S},{tol:g},{etq},{e:.2e},{cuenta[0]/S:.0f},{(st[:,2]>=1).sum()},{(~ok).sum()},{sec:.3f},{dic}'
                print(linea+('  | '+' | '.join(log) if log else ''), flush=True); out.write(linea+'\n'); out.flush()

if __name__ == '__main__': main()
