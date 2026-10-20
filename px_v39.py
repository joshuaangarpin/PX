"""PX-GPU v3.9 — (7 cifras solo desde 1e-5; Reviewer mira la PEOR cadena) — (v3.8: bucle de pasos entero dentro de la tarjeta: cadena_fusionada.h) — (linea 3 abre el bloque) — (colchon reajustado con el planificador) — (planificador de picos del primer recorrido) — (ciclo 5 de Josh activo; colchon objetivo 50%) — (reglas del nucleo comun C99) — conductor de recursos heterogeneos (patente CA 3,324,737) sobre DOP853.
Recursos que la PX gobierna:
  PRECISION : f32 (7 cifras) | f32k (7 cifras + Kahan: guarda 'lo que se perdio al redondear') | f64 (16 cifras)
  BACKEND   : tarjeta (CUDA, nucleos en C) | procesador (NumPy)      [capa HAL de LI-Madre]
  MEMORIA   : VRAM rapida; si no cabe, por tandas desde la RAM       [memoria rapida/media de LI-Madre]
  TOLERANCIA: colchon autocalibrado; CONTROL DE PASO: I o PI (Gustafsson), elegido por prueba
Reglas PX v4: un cambio a la vez, bloqueo de 2 bloques tras subir, devolucion tras 3 bloques sanos.
Residuo de precision (PX v4): compara la fuerza en 7 y 16 cifras -> decide si 7 cifras alcanzan, sin corridas de prueba.
Reviewer (LI-X): recalcula 64 cadenas en 16 cifras por un camino independiente; dictamen en 3 estados (TraceCore):
  DENTRO / INDETERMINADO / FUERA -> si FUERA, cuarentena y se repite todo en 16 cifras.
Uso: python px_v3.py   -> px_v39_res.csv
"""
import sys, time, os, json
import numpy as np
from px_nucleo import PxEstado
from scipy.integrate._ivp import dop853_coefficients as C
try:
    import cupy as cp; cp.zeros(1).sum(); GPU = True
except Exception as e:
    print('Sin tarjeta:', e); GPU = False

N, GAMMA, NS, SUB, SUBR = 256, .6, C.N_STAGES, 256, 64
AM = np.zeros((13, 13)); AM[:NS, :NS] = C.A[:NS, :NS]; AM[NS, :NS] = C.B

# ------------------------------------------------------------------ nucleos C para la tarjeta
SRC = r'''
#define NN 256
#define GAM 0.6
typedef TT T;
__device__ __forceinline__ T inc(const T* ylo,const T* K,const T* a,int s,T h,long long off,long long st,int kah){
  T r=0; for(int k=0;k<s;k++){T c=a[k]; if(c!=(T)0) r+=c*K[k*st+off];} r*=h; if(kah) r+=ylo[off]; return r;}
extern "C" __global__ void stage(const T* y,const T* ylo,const T* K,const T* A,int s,T h,T* Ko,T* yo,T* yloo,int w,int kah,int B){
  long long idx=blockIdx.x*(long long)blockDim.x+threadIdx.x; if(idx>=(long long)B*NN) return;
  int b=(int)(idx/NN), i=(int)(idx%NN); long long base=(long long)b*2*NN, st=(long long)B*2*NN; const T* a=A+s*13;
  T dx=inc(ylo,K,a,s,h,base+i,st,kah), dv=inc(ylo,K,a,s,h,base+NN+i,st,kah);
  T x0=y[base+i]+dx, v0=y[base+NN+i]+dv, xm=0, xp=0;
  if(i>0) xm=y[base+i-1]+inc(ylo,K,a,s,h,base+i-1,st,kah);
  if(i<NN-1) xp=y[base+i+1]+inc(ylo,K,a,s,h,base+i+1,st,kah);
  T dl=x0-xm, dr=xp-x0;
  Ko[base+i]=v0; Ko[base+NN+i]=-(dl+dl*dl*dl)+(dr+dr*dr*dr)-(T)GAM*v0;
  if(w){ yo[base+i]=x0; yo[base+NN+i]=v0;
    if(kah){ yloo[base+i]=dx-(x0-y[base+i]); yloo[base+NN+i]=dv-(v0-y[base+NN+i]); } } }
extern "C" __global__ void stage2(const T* y,const T* ylo,const T* K,const T* A,int s,T h,T* Ko,T* yo,T* yloo,int w,int kah,int B){
  /* un bloque = una cadena; cada hilo calcula SU posicion una sola vez y la comparte (memoria compartida) */
  __shared__ T sx[NN]; int b=blockIdx.x, i=threadIdx.x; if(b>=B) return;
  long long base=(long long)b*2*NN, st=(long long)B*2*NN; const T* a=A+s*13;
  T dx=inc(ylo,K,a,s,h,base+i,st,kah), dv=inc(ylo,K,a,s,h,base+NN+i,st,kah);
  T x0=y[base+i]+dx, v0=y[base+NN+i]+dv; sx[i]=x0; __syncthreads();
  T xm=i>0?sx[i-1]:(T)0, xp=i<NN-1?sx[i+1]:(T)0, dl=x0-xm, dr=xp-x0;
  Ko[base+i]=v0; Ko[base+NN+i]=-(dl+dl*dl*dl)+(dr+dr*dr*dr)-(T)GAM*v0;
  if(w){ yo[base+i]=x0; yo[base+NN+i]=v0;
    if(kah){ yloo[base+i]=dx-(x0-y[base+i]); yloo[base+NN+i]=dv-(v0-y[base+NN+i]); } } }
extern "C" __global__ void stagep(const T* y,const T* ylo,const T* K,const T* A,int s,const double* hb,const int* act,T* Ko,T* yo,T* yloo,int w,int kah,int B){
  /* PASO PROPIO POR CADENA: cada cadena (bloque) usa su h; las cadenas terminadas no trabajan */
  __shared__ T sx[NN]; int b=blockIdx.x, i=threadIdx.x; if(b>=B||!act[b]) return;
  long long base=(long long)b*2*NN, st=(long long)B*2*NN; const T* a=A+s*13; T h=(T)hb[b];
  T dx=inc(ylo,K,a,s,h,base+i,st,kah), dv=inc(ylo,K,a,s,h,base+NN+i,st,kah);
  T x0=y[base+i]+dx, v0=y[base+NN+i]+dv; sx[i]=x0; __syncthreads();
  T xm=i>0?sx[i-1]:(T)0, xp=i<NN-1?sx[i+1]:(T)0, dl=x0-xm, dr=xp-x0;
  Ko[base+i]=v0; Ko[base+NN+i]=-(dl+dl*dl*dl)+(dr+dr*dr*dr)-(T)GAM*v0;
  if(w){ yo[base+i]=x0; yo[base+NN+i]=v0;
    if(kah){ yloo[base+i]=dx-(x0-y[base+i]); yloo[base+NN+i]=dv-(v0-y[base+NN+i]); } } }
extern "C" __global__ void errp(const T* y,const T* yn,const T* K,const T* E5,const T* E3,double rtol,double atol,const int* act,int B,double* s5o,double* s3o){
  __shared__ double s5[NN], s3[NN]; int b=blockIdx.x, i=threadIdx.x; if(b>=B||!act[b]) return;
  long long M=(long long)B*2*NN; double e5=0,e3=0;
  for(int r=0;r<2;r++){ long long idx=(long long)b*2*NN+r*NN+i; T a5=0,a3=0;
    for(int j=0;j<13;j++){T k=K[j*M+idx]; a5+=E5[j]*k; a3+=E3[j]*k;}
    double sc=atol+fmax(fabs((double)y[idx]),fabs((double)yn[idx]))*rtol; double u=(double)a5/sc, q=(double)a3/sc; e5+=u*u; e3+=q*q; }
  s5[i]=e5; s3[i]=e3; __syncthreads();
  for(int w=NN/2;w>0;w>>=1){ if(i<w){s5[i]+=s5[i+w]; s3[i]+=s3[i+w];} __syncthreads(); }
  if(i==0){ s5o[b]=s5[0]; s3o[b]=s3[0]; } }
extern "C" __global__ void acepta(T* y,T* ylo,const T* yn,const T* ynlo,T* K,const double* s5,const double* s3,double* hb,double* t,double* eold,int* rej,int* act,
    double t1,double seg,double fmx,double fmn,double bet,double ex,int kah,int B){
  /* v3.1: cada cadena decide en la tarjeta si acepta su paso, ajusta su h y copia su estado (sin volver al procesador) */
  __shared__ int ac; int b=blockIdx.x, i=threadIdx.x; if(b>=B) return;
  int a0=act[b]; __syncthreads(); if(!a0) return;
  if(i==0){ double h=hb[b], S5=s5[b], S3=s3[b]; double en=(S5==0&&S3==0)?0:h*S5/sqrt((S5+.01*S3)*2*NN); if(!isfinite(en)) en=1e10;
    double enp=fmax(en,1e-300);
    if(en<1){ double fac=en==0?fmx:fmin(fmx,seg*pow(enp,ex+.75*bet)*pow(eold[b],bet)); if(rej[b]) fac=fmin(1.,fac);
      t[b]+=h; eold[b]=fmax(en,1e-4); double rem=t1-t[b]; act[b]=rem>1e-12; hb[b]=fmin(h*fac,fmax(rem,1e-300)); rej[b]=0; ac=1; }
    else { hb[b]=h*fmax(fmn,seg*pow(enp,ex)); rej[b]=1; ac=0; } }
  __syncthreads();
  if(ac){ long long M=(long long)B*2*NN; for(int r=0;r<2;r++){ long long idx=(long long)b*2*NN+r*NN+i; y[idx]=yn[idx]; if(kah) ylo[idx]=ynlo[idx]; K[idx]=K[12*M+idx]; } } }
extern "C" __global__ void err(const T* y,const T* yn,const T* K,const T* E5,const T* E3,double rtol,double atol,long long M,double* out){
  __shared__ double s5[256], s3[256]; long long idx=blockIdx.x*(long long)blockDim.x+threadIdx.x; double e5=0,e3=0;
  if(idx<M){ T a5=0,a3=0; for(int j=0;j<13;j++){T k=K[j*M+idx]; a5+=E5[j]*k; a3+=E3[j]*k;}
    double sc=atol+fmax(fabs((double)y[idx]),fabs((double)yn[idx]))*rtol; e5=(double)a5/sc; e3=(double)a3/sc; }
  s5[threadIdx.x]=e5*e5; s3[threadIdx.x]=e3*e3; __syncthreads();
  for(int w=blockDim.x/2;w>0;w>>=1){ if(threadIdx.x<w){s5[threadIdx.x]+=s5[threadIdx.x+w]; s3[threadIdx.x]+=s3[threadIdx.x+w];} __syncthreads(); }
  if(threadIdx.x==0){ atomicAdd(out,s5[0]); atomicAdd(out+1,s3[0]); } }
'''
RUNGS = {'f32': (np.float32, 0), 'f32k': (np.float32, 1), 'f64': (np.float64, 0)}   # f32k se conserva solo como referencia; la PX ya no lo usa
BYTES = {'f32': 16*4, 'f32k': 19*4, 'f64': 16*8}          # bytes por numero de estado (K + copias)

class Atasco(Exception): pass
NFEV = [0]; LIM = [10**15]

class GPUBack:
    name = 'GPU'
    def __init__(self):
        self.m = {}
    def mod(self, dt):
        k = np.dtype(dt).name
        if k not in self.m:
            m = cp.RawModule(code=SRC.replace('TT', 'float' if dt == np.float32 else 'double'), options=('-std=c++11',))
            self.m[k] = (m.get_function('stage'), m.get_function('err'), cp.asarray(AM, dt), cp.asarray(C.E5, dt), cp.asarray(C.E3, dt), m.get_function('stage2'), m.get_function('stagep'), m.get_function('errp'), m.get_function('acepta'))
        return self.m[k]
    nucleo = 'stage'
    def elige_nucleo(self, B=8192):
        """punto 3: la PX comprueba que el nucleo con memoria compartida da EXACTAMENTE lo mismo y elige el mas rapido"""
        res = {}
        for dt in (np.float32, np.float64):
            y = cp.asarray(y0(0, B), dt); K = cp.asarray(np.random.default_rng(1).standard_normal((13,)+y.shape)*.01, dt)
            outs = {}
            for nombre in ('stage', 'stage2'):
                self.nucleo = nombre; Ko = cp.zeros(y.shape, dt); yo = cp.zeros(y.shape, dt)
                self.stage(dt, y, y, K, 7, .05, Ko, yo, yo, 1, 0); outs[nombre] = cp.asnumpy(Ko)
                self.sync(); t0 = time.perf_counter()
                for r in range(30): self.stage(dt, y, y, K, 1+r % 11, .01, Ko, yo, yo, 0, 0)
                self.sync(); res[(nombre, np.dtype(dt).name)] = (time.perf_counter()-t0)/30
            if not np.array_equal(outs['stage'], outs['stage2']):
                self.nucleo = 'stage'; return f'stage2 NO coincide en {np.dtype(dt).name}: se usa el original'
        rapido = sum(res[('stage2', d)] for d in ('float32', 'float64')) < sum(res[('stage', d)] for d in ('float32', 'float64'))
        self.nucleo = 'stage2' if rapido else 'stage'
        return ' '.join(f'{n}/{d}={v*1e3:.2f}ms' for (n, d), v in res.items())+f' -> usa {self.nucleo}'
    def asarray(self, a, dt): return cp.asarray(a, dt)
    def zeros(self, sh, dt): return cp.zeros(sh, dt)
    def np(self, a): return cp.asnumpy(a)
    def sync(self): cp.cuda.Stream.null.synchronize()
    def stage(self, dt, y, ylo, K, s, h, Ko, yo, yloo, w, kah):
        md = self.mod(dt); B = y.shape[0]
        args = (y, ylo, K, md[2], np.int32(s), dt(h), Ko, yo, yloo, np.int32(w), np.int32(kah), np.int32(B))
        if self.nucleo == 'stage2': md[5]((B,), (N,), args)
        else: md[0](((B*N+255)//256,), (256,), args)
    xp = cp if GPU else None
    def stagep(self, dt, y, ylo, K, s, hb, act, Ko, yo, yloo, w, kah):
        md = self.mod(dt); B = y.shape[0]
        md[6]((B,), (N,), (y, ylo, K, md[2], np.int32(s), hb, act, Ko, yo, yloo, np.int32(w), np.int32(kah), np.int32(B)))
    def errp(self, dt, y, yn, K, rtol, atol, act):
        md = self.mod(dt); B = y.shape[0]; s5 = cp.zeros(B); s3 = cp.zeros(B)
        md[7]((B,), (N,), (y, yn, K, md[3], md[4], np.float64(rtol), np.float64(atol), act, np.int32(B), s5, s3)); return s5, s3
    def acepta(self, dt, y, ylo, yn, ynlo, K, s5, s3, hb, t, eold, rej, act, t1, ctl, kah):
        md = self.mod(dt); B = y.shape[0]; seg, fmx, fmn, bet, kk = ctl
        md[8]((B,), (N,), (y, ylo, yn, ynlo, K, s5, s3, hb, t, eold, rej, act, np.float64(t1), np.float64(seg), np.float64(fmx),
              np.float64(fmn), np.float64(bet), np.float64(-kk/8), np.int32(kah), np.int32(B)))
    def err(self, dt, y, yn, K, rtol, atol, out):
        _, er, _, E5, E3 = self.mod(dt)[:5]; M = y.size; out.fill(0)
        er(((M+255)//256,), (256,), (y, yn, K, E5, E3, np.float64(rtol), np.float64(atol), np.int64(M), out))
        return out.get()

class CPUBack:
    """procesador: misma matematica en NumPy (16 cifras)"""
    name = 'CPU'
    def asarray(self, a, dt): return np.array(a, dt)
    def zeros(self, sh, dt): return np.zeros(sh, dt)
    def np(self, a): return np.asarray(a)
    def sync(self): pass
    def stage(self, dt, y, ylo, K, s, h, Ko, yo, yloo, w, kah):
        d = h*np.tensordot(AM[s, :s], K[:s], 1) if s else 0*y
        if kah: d = d+ylo
        x = y+d; xx, v = x[:, :N], x[:, N:]; z = np.zeros((y.shape[0], 1))
        dd = np.diff(np.concatenate([z, xx, z], 1), axis=1); F = dd+dd**3
        Ko[:, :N] = v; Ko[:, N:] = F[:, 1:]-F[:, :-1]-GAMMA*v
        if w: yo[...] = x
    xp = __import__("numpy")
    def stagep(self, dt, y, ylo, K, s, hb, act, Ko, yo, yloo, w, kah):
        a = act.astype(bool); tmp = np.empty_like(Ko); tmpy = np.empty_like(y)
        d = (hb[:, None]*np.tensordot(AM[s, :s], K[:s], 1)) if s else 0*y
        if kah: d = d+ylo
        x = y+d; xx, v = x[:, :N], x[:, N:]; z = np.zeros((y.shape[0], 1))
        dd = np.diff(np.concatenate([z, xx, z], 1), axis=1); F = dd+dd**3
        tmp[:, :N] = v; tmp[:, N:] = F[:, 1:]-F[:, :-1]-GAMMA*v
        Ko[a] = tmp[a]
        if w: yo[a] = x[a]
    def errp(self, dt, y, yn, K, rtol, atol, act):
        a5 = np.tensordot(C.E5, K, 1); a3 = np.tensordot(C.E3, K, 1)
        sc = atol+np.maximum(abs(y), abs(yn))*rtol
        return ((a5/sc)**2).sum(1), ((a3/sc)**2).sum(1)
    def acepta(self, dt, y, ylo, yn, ynlo, K, s5, s3, hb, t, eold, rej, act, t1, ctl, kah):
        seg, fmx, fmn, bet, kk = ctl; ex = -kk/8; a = act.astype(bool)
        en = np.where((s5 == 0) & (s3 == 0), 0., hb*s5/np.sqrt((s5+.01*s3)*2*N+1e-300)); en = np.where(np.isfinite(en), en, 1e10)
        enp = np.maximum(en, 1e-300); acc = a & (en < 1); rech = a & ~acc
        fac = np.where(en == 0, fmx, np.minimum(fmx, seg*enp**(ex+.75*bet)*eold**bet)); fac = np.where(rej == 1, np.minimum(1., fac), fac)
        t[acc] += hb[acc]; eold[acc] = np.maximum(en[acc], 1e-4); rem = t1-t
        hb[:] = np.where(acc, np.minimum(hb*fac, np.maximum(rem, 1e-300)), np.where(rech, hb*np.maximum(fmn, seg*enp**ex), hb))
        rej[:] = np.where(acc, 0, np.where(rech, 1, rej)); act[:] = np.where(acc, (rem > 1e-12).astype(np.int32), act)
        y[acc] = yn[acc]; K[0][acc] = K[NS][acc]
        if kah: ylo[acc] = ynlo[acc]
    def err(self, dt, y, yn, K, rtol, atol, out):
        Kf = K.reshape(13, -1); a5 = C.E5 @ Kf; a3 = C.E3 @ Kf
        sc = atol+np.maximum(abs(y.ravel()), abs(yn.ravel()))*rtol
        return np.sum((a5/sc)**2), np.sum((a3/sc)**2)

BACK = {'GPU': GPUBack() if GPU else None, 'CPU': CPUBack()}

CTL = {'I': (.9, 10., .2, 0., 1.), 'PI': (.9, 10., .2, .04, 1.), 'EVO': (.8727, 9.897, .2006, 0., .9825)}

# ------------------------------------------------------------------ v3.8: BUCLE FUSIONADO (todo dentro de la tarjeta)
AQUI = os.path.dirname(os.path.abspath(__file__))
FUSION = os.environ.get('PX_FUSION', '1') == '1'
class Fusion:
    """una llamada = las 10 etapas de golpes de TODAS las cadenas de la tanda; nada vuelve al procesador entre pasos.
    En la tarjeta: NVRTC compila cadena_fusionada.h. En el procesador: el MISMO texto en C99 (gcc o zig)."""
    def __init__(self): self.cache = {}
    def _cpu(self, dt):
        import ctypes, subprocess, hashlib, tempfile
        T = 'float' if dt == np.float32 else 'double'
        if T in self.cache: return self.cache[T]
        src = f'typedef {T} T;\n#define PX_CPU\n'+open(os.path.join(AQUI, 'cadena_fusionada.h')).read()
        h = hashlib.md5(src.encode()).hexdigest()[:10]; d = tempfile.gettempdir()
        c = os.path.join(d, f'pxcf_{h}.c'); so = os.path.join(d, f'pxcf_{h}'+('.dll' if os.name == 'nt' else '.so'))
        if not os.path.exists(so):
            open(c, 'w').write(src)
            if os.name == 'nt': cmd = [sys.executable, '-m', 'ziglang', 'cc', '-target', 'x86_64-windows-gnu', '-std=c99', '-O2', '-shared', '-o', so, c]
            else: cmd = ['gcc', '-std=c99', '-O2', '-shared', '-fPIC', '-o', so, c, '-lm']
            subprocess.check_call(cmd)
        lib = ctypes.CDLL(so); self.cache[T] = lib; return lib
    def _gpu(self, dt):
        T = 'float' if dt == np.float32 else 'double'
        if ('g', T) not in self.cache:
            m = cp.RawModule(code=f'typedef {T} T;\n'+open(os.path.join(AQUI, 'cadena_fusionada.h')).read(), options=('-std=c++11',))
            self.cache[('g', T)] = m.get_function('cadenas')
        return self.cache[('g', T)]
    def corre(self, dev, rung, a, b, rtol, maxint, techo=1.1, ciclo5=1):
        dt = RUNGS[rung][0]; seg, fmx, fmn, bet, kk = CTL['EVO']; ex = -kk/8; B = b-a
        Y0 = np.ascontiguousarray(y0(a, b), dt); AMP = np.ascontiguousarray(AMPS[:, a:b], dt); PR = np.ascontiguousarray(PROF, dt)
        A = np.ascontiguousarray(AM, np.float64); Bw = np.ascontiguousarray(C.B, np.float64)
        E5 = np.ascontiguousarray(C.E5, np.float64); E3 = np.ascontiguousarray(C.E3, np.float64)
        if dev == 'GPU':
            f = self._gpu(dt); g = [cp.asarray(x) for x in (Y0, AMP, PR, A, Bw, E5, E3)]; Yo = cp.zeros_like(g[0]); st = cp.zeros(4*B, cp.int32)
            f((B,), (N,), (np.int32(B), g[0], Yo, g[1], g[2], g[3], g[4], g[5], g[6], np.float64(rtol), np.float64(seg), np.float64(fmx),
                           np.float64(fmn), np.float64(ex), np.float64(techo), np.int32(ciclo5), np.int64(maxint), st))
            cp.cuda.Stream.null.synchronize(); return cp.asnumpy(Yo).astype(np.float64), cp.asnumpy(st).reshape(B, 4)
        import ctypes
        lib = self._cpu(dt); Yo = np.zeros_like(Y0); st = np.zeros(4*B, np.int32); P = lambda x: ctypes.c_void_p(x.ctypes.data); d = ctypes.c_double
        lib.cadenas(ctypes.c_int(B), P(Y0), P(Yo), P(AMP), P(PR), P(A), P(Bw), P(E5), P(E3), d(rtol), d(seg), d(fmx), d(fmn), d(ex),
                    d(techo), ctypes.c_int(ciclo5), ctypes.c_longlong(maxint), P(st))
        return Yo.astype(np.float64), st.reshape(B, 4)
FUS = Fusion()

FUS_MULT = {1e-3: .25, 1e-4: .75, 1e-5: 1., 1e-6: .65, 1e-7: 1., 1e-8: .9, 1e-9: 1.}
# medido (256 cadenas, 3 grupos de golpes): con paso POR CADENA el colchon se ajusta para que el peor error quede IGUAL O MEJOR
# que en la v3.7 en cada tolerancia (regla: nunca perder precision)
def corre_fusion(back, rung, B, tol, cush, nfb, r, log):
    """v3.8: misma PX (colchon, ciclo 5, planificador, precision por cadena, Reviewer) con el bucle entero en la tarjeta"""
    cush = cush*FUS_MULT[min(FUS_MULT, key=lambda q: abs(np.log10(q)-np.log10(tol)))]
    log.append(f'residuo={r:.1e} elige={back}/{rung} colchon={cush:.2f} bucle=FUSIONADO')
    maxint = int(10*8*nfb/NS)+100                       # presupuesto por cadena (como la v3.7: 8x lo esperado por bloque)
    Bc = min(B, 65536); Yf = []; subieron = 0; sin_terminar = 0
    for a in range(0, B, Bc):
        b = min(B, a+Bc); Y, st = FUS.corre(back, rung, a, b, tol*cush, maxint)
        CADENA[0] += int(st[:, 0].astype(np.int64).sum())*NS
        mal = np.where(st[:, 2] < 0)[0]
        if len(mal):                                    # la cadena que se atasca se repite en 16 cifras con 10x presupuesto
            for i in mal:                               # (v3.9: antes, si ya estaba en 16 cifras, se devolvia sin terminar)
                Y2, st2 = FUS.corre(back, 'f64', a+i, a+i+1, tol*cush, 10*maxint); Y[i] = Y2[0]; CADENA[0] += int(st2[0, 0])*NS
                if st2[0, 2] < 0: sin_terminar += 1
            subieron += len(mal)
        Yf.append(Y)
    Yf = np.concatenate(Yf); log.append(f'repetidas_en_16={subieron} sin_terminar={sin_terminar}')
    if sin_terminar: raise Atasco()
    if B < int(os.environ.get('PX_REV_MIN', '8192')):
        log.append('reviewer omitido: con pocas cadenas costaria casi lo mismo que la corrida')
        return Yf, f'{back}/{rung}/fus', cush, 'NO_REVISADO'
    R = SUBR; Yr = bloques(BACK['GPU'] if GPU else BACK['CPU'], 'f64', y0(0, R), 0, R, tol*.1)   # v3.9: referencia 10x mas estricta (como la PX general)
    d = float(np.sqrt(np.mean((Yf[:R]-Yr)**2, 1)).max())   # v3.9: la PEOR cadena de la muestra (antes: el promedio, que escondio un 1.26x)
    dictamen = 'DENTRO' if d <= tol else ('INDETERMINADO' if d <= 3*tol else 'FUERA')
    if dictamen == 'FUERA': Yf = fijo('GPU' if GPU else 'CPU', 'f64', B, tol); log.append('CUARENTENA->f64')
    log.append(f'reviewer={d:.1e} {dictamen}')
    return Yf, f'{back}/{rung}/fus', cush, dictamen
def plan_h(plan, tau):
    """el paso que el mapa del primer recorrido uso en ese momento del bloque"""
    ts, hs = plan; i = int(np.searchsorted(ts, tau, 'right'))-1
    return float(hs[max(0, min(i, len(hs)-1))])
def dop853(be, rung, y, ylo, t0, t1, rtol, atol, beta='I', h=None, plan=None, pvar='no'):
    """un bloque [t0,t1]. beta>0 -> controlador PI (Gustafsson/Hairer), beta=0 -> clasico (I)"""
    dt, kah = RUNGS[rung]; B = y.shape[0]
    K = be.zeros((13,)+y.shape, dt); yn = be.zeros(y.shape, dt); ynlo = be.zeros(y.shape, dt)
    out = be.zeros(2, np.float64) if be.name == 'GPU' else None
    be.stage(dt, y, ylo, K, 0, 0., K[0], yn, ynlo, 0, kah); NFEV[0] += 1
    seg, fmx, fmn, bet, kk = CTL[beta]; ex = -kk/8
    t = t0; h = h or .01; hs = []; eold = 1e-4; RECH[0] = 0
    while t < t1:
        rej = False
        while True:
            if NFEV[0] > LIM[0]: raise Atasco()
            tn = min(t+h, t1); h = tn-t
            for s in range(1, NS): be.stage(dt, y, ylo, K, s, h, K[s], yn, ynlo, 0, kah)
            be.stage(dt, y, ylo, K, NS, h, K[NS], yn, ynlo, 1, kah); NFEV[0] += NS; CADENA[0] += NS*B
            s5, s3 = be.err(dt, y, yn, K, rtol, atol, out)
            en = 0. if s5 == 0 and s3 == 0 else h*s5/np.sqrt((s5+.01*s3)*y.size)
            if not np.isfinite(en): en = 1e10
            if en < 1:
                if en == 0: fac = fmx
                else: fac = min(fmx, seg*en**(ex+.75*bet)*eold**bet)
                if rej: fac = min(1., fac)
                eold = max(en, 1e-4); t = tn; y, yn = yn, y; ylo, ynlo = ynlo, ylo
                K[0] = K[NS]; hs.append((tn-h-t0, h)); h *= fac
                if plan is not None and not rej and pvar != 'no':     # PLANIFICADOR DE PICOS: el mapa propone, el control vigila
                    hp = plan_h(plan, t-t0)
                    if pvar == 'piso': h = max(h, .9*hp)
                    elif pvar == 'media': h = float(np.sqrt(h*hp))
                    elif pvar == 'techo': h = min(h, TECHO*hp)
                break
            h *= max(fmn, seg*en**ex); rej = True; RECH[0] += 1
    return y, ylo, hs
RECH = [0]

PC_OK = True
CADENA = [0, 0]   # [intentos por cadena acumulados, cadenas] -> evaluaciones promedio por cadena
def dop853_pc(be, rung, y, ylo, t0, t1, rtol, atol, beta='EVO', h=None):
    """PASO PROPIO POR CADENA; v3.1: la decision de aceptar/rechazar y la copia del estado se hacen DENTRO de la tarjeta"""
    dt, kah = RUNGS[rung]; B = y.shape[0]; xp = be.xp
    K = be.zeros((13,)+y.shape, dt); yn = be.zeros(y.shape, dt); ynlo = be.zeros(y.shape, dt)
    t = xp.full(B, float(t0)); hb = xp.full(B, min(h or .01, t1-t0)); act = xp.ones(B, np.int32); rej = xp.zeros(B, np.int32); eold = xp.full(B, 1e-4)
    be.stagep(dt, y, ylo, K, 0, hb, act, K[0], yn, ynlo, 0, kah); NFEV[0] += 1
    while True:
        na = int(act.sum())
        if na == 0: break
        if NFEV[0] > LIM[0]: raise Atasco()
        for s in range(1, NS): be.stagep(dt, y, ylo, K, s, hb, act, K[s], yn, ynlo, 0, kah)
        be.stagep(dt, y, ylo, K, NS, hb, act, K[NS], yn, ynlo, 1, kah); NFEV[0] += NS; CADENA[0] += NS*na
        s5, s3 = be.errp(dt, y, yn, K, rtol, atol, act)
        be.acepta(dt, y, ylo, yn, ynlo, K, s5, s3, hb, t, eold, rej, act, t1, CTL[beta], kah)
    return y, ylo, []

# ------------------------------------------------------------------ problema: B cadenas FPU golpeadas
GRUPO = int(os.environ.get('PX_GRUPO', '0'))   # 0 = grupo de siempre; otro = golpes distintos (para comprobar reglas)
rng = np.random.default_rng(GRUPO); BMAX = 262144
i_ = np.arange(N); c_ = .25*(N-1); z_ = (i_-c_)/5; g_ = np.exp(-.5*z_*z_)
Y0B = np.r_[.18*g_*np.cos(.55*(i_-c_)), .08*g_*np.sin(.55*(i_-c_))]
PROF = np.exp(-.5*((i_-64)/3.)**2)*np.cos(.8*(i_-64))
AMPS = .8+.4*rng.random((10, BMAX)); ESC = .9+.2*rng.random(BMAX)
def y0(a, b):
    Y = np.tile(Y0B, (b-a, 1)); Y[:, :N] *= ESC[a:b, None]; return Y

def split(be, Y, rung):
    """estado en 64 bits -> (alto, bajo) en el tipo del escalon (Kahan guarda el resto)"""
    dt, kah = RUNGS[rung]; hi = be.asarray(Y, dt)
    lo = be.asarray(Y-be.np(hi).astype(np.float64), dt) if kah else be.zeros(hi.shape, dt)
    return hi, lo
def junta(be, hi, lo, rung):
    return be.np(hi).astype(np.float64)+(be.np(lo).astype(np.float64) if RUNGS[rung][1] else 0)

MAPA = [None]     # PLANIFICADOR DE PICOS (LI-C99): pasos (momento, tamano) del primer recorrido
TECHO = float(os.environ.get('PX_TECHO', '1.1'))
C5_VAR = os.environ.get('CICLO5_VAR', 'p3')   # v3.7: la LINEA (3) sola abre el bloque siguiente (prueba de lineas 2,3,4 de Josh: 0-6% menos, 3 grupos)
PLAN_VAR = os.environ.get('PLAN_VAR', 'techo'); PLAN_FUENTE = os.environ.get('PLAN_FUENTE', 'ultimo')
# medido en 3 grupos de golpes distintos (64 cadenas): 'techo' = el paso no supera 1.1x el que uso el bloque anterior en ese
# mismo momento -> menos rechazos tras cada golpe. Ahorro 0-6.5%, nunca peor en los grupos de comprobacion (1 y 2).
CICLO5 = [None]   # CICLO 5 (idea de Josh): la media de los pasos 3 y 4 de un bloque abre el bloque siguiente
def bloques(be, rung, Y, a, b, tol, k0=0, k1=10, beta='I', mem=False, pc=False, dev=False, h0=None):
    """corre los bloques k0..k1-1 de las cadenas [a,b).
    v3.2: el estado NO sale de la tarjeta entre bloques; los golpes se suman en la VRAM.
    Y puede venir de la memoria normal (float64) o ya estar en la tarjeta; dev=True lo devuelve en la tarjeta."""
    dt, kah = RUNGS[rung]
    if kah:   # escalon Kahan (solo referencia, la PX ya no lo usa): camino antiguo
        hi, lo = split(be, be.np(Y).astype(np.float64), rung); h = None
        for k in range(k0, k1):
            hi, lo, hs = (dop853_pc if pc else dop853)(be, rung, hi, lo, 10.*k, 10.*k+10, tol, tol*1e-3, beta, None)
            if k < 9:
                Yk = junta(be, hi, lo, rung); Yk[:, N:] += AMPS[k+1, a:b, None]*PROF; hi, lo = split(be, Yk, rung)
        out = junta(be, hi, lo, rung); return be.asarray(out, np.float64) if dev else out
    hi = be.asarray(Y, dt) if isinstance(Y, np.ndarray) and be.name == 'GPU' else Y.astype(dt)   # siempre una copia
    lo = be.zeros(hi.shape, dt); P = be.asarray(PROF, dt); h = h0
    for k in range(k0, k1):
        if pc: hi, lo, hs = dop853_pc(be, rung, hi, lo, 10.*k, 10.*k+10, tol, tol*1e-3, beta, h if mem else None)
        else:
            plan = MAPA[0] if mem else None
            hi, lo, hs = dop853(be, rung, hi, lo, 10.*k, 10.*k+10, tol, tol*1e-3, beta, h if mem else None, plan, PLAN_VAR)
            if mem and len(hs) > 4 and (MAPA[0] is None or PLAN_FUENTE == 'ultimo'):
                MAPA[0] = (np.array([q[0] for q in hs]), np.array([q[1] for q in hs]))
        if mem and len(hs) > 4:
            par = {'media12': (0, 2), 'p2': (1, 2), 'p3': (2, 3), 'p4': (3, 4)}.get(C5_VAR, (2, 4))   # p2/p3/p4: lineas (2),(3),(4) de Josh
            h = float(np.mean([q[1] for q in hs[par[0]:par[1]]]))
        if k < 9: hi[:, N:] += be.asarray(AMPS[k+1, a:b, None], dt)*P      # golpe dentro de la VRAM
    if mem: CICLO5[0] = h
    return hi if dev else be.np(hi).astype(np.float64)

def cabe(rung, B):
    """VRAM: cuantas cadenas caben de una vez en este escalon (memoria rapida); el resto espera en RAM"""
    if not GPU: return B
    libre = cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    return max(SUBR, min(B, int(.7*libre/(BYTES[rung]*2*N))))

def fijo(back, rung, B, tol, pc=False):
    """motor fijo (sin PX), por tandas si no cabe en VRAM"""
    be = BACK[back]; Bc = cabe(rung, B) if back == 'GPU' else B; Yf = []
    for a in range(0, B, Bc):
        b = min(B, a+Bc); Yf.append(bloques(be, rung, y0(a, b), a, b, tol, pc=pc))
        if GPU: cp.get_default_memory_pool().free_all_blocks()
    return np.concatenate(Yf)

# ------------------------------------------------------------------ la PX v3
def residuo_precision(be):
    """PX v4: residuo de precision = cuanto cambia la fuerza al redondear a 7 cifras (relativo)"""
    Y = y0(0, 8); out = []
    for rung in ('f64', 'f32'):
        dt, _ = RUNGS[rung]; y = be.asarray(Y, dt); K = be.zeros((13,)+y.shape, dt)
        be.stage(dt, y, y, K, 0, 0., K[0], y, y, 0, 0); out.append(be.np(K[0]).astype(np.float64))
    return float(np.sqrt(np.mean((out[0]-out[1])**2))/np.sqrt(np.mean(out[0]**2)))

def t_eval(back, rung, B):
    be = BACK[back]; dt, kah = RUNGS[rung]; Bm = min(B, cabe(rung, B)) if back == 'GPU' else min(B, 64)
    y = be.asarray(y0(0, Bm), dt); K = be.zeros((13,)+y.shape, dt); reps = 30 if back == 'GPU' else 3
    be.sync(); t0 = time.perf_counter()
    for r in range(reps): be.stage(dt, y, y, K, 1+r % 11, .01, K[1+r % 11], y, y, 0, kah)
    be.sync(); return (time.perf_counter()-t0)/reps*(B/Bm)          # segundos por evaluacion para B cadenas

UMBRAL = {'f32': .5, 'f32k': .3}   # medido: techo de 7 cifras ~2e-8 con residuo 1.2e-7    # tol >= UMBRAL*residuo -> el escalon es admisible

RESIDUO = [None]
try: VELOC = json.load(open('px_velocidades.json'))
except Exception: VELOC = {}
def px3(B, tol, log):
    if RESIDUO[0] is None: RESIDUO[0] = residuo_precision(BACK['GPU'] if GPU else BACK['CPU'])
    r = RESIDUO[0]
    cand = [('CPU', 'f64')]+([('GPU', p) for p in ('f32', 'f64')] if GPU else [])
    if str(B) not in VELOC:      # memoria: se mide una sola vez por tamano y se guarda para siempre
        VELOC[str(B)] = {f'{bk}/{p}': t_eval(bk, p, B) for bk, p in cand}
        try:                                             # guardado seguro (revision de codigo 20 oct)
            with open('px_velocidades.json.tmp', 'w') as f: json.dump(VELOC, f)
            os.replace('px_velocidades.json.tmp', 'px_velocidades.json')
        except Exception as ex: print('aviso: no se pudo guardar px_velocidades.json:', ex, flush=True)
    else: log.append('velocidades desde memoria')
    # v3.9: medido en tu RTX 4050: con 7 cifras y 1e-6 la PEOR cadena llego a 1.26x lo pedido; en 16 cifras con el bucle en la
    # tarjeta queda en 0.31x y cuesta solo 14-20% mas de tiempo (en 1e-7 cuesta lo mismo o menos). 7 cifras solo desde 1e-5.
    cand = [(bk, p) for bk, p in cand if p == 'f64' or (tol >= UMBRAL[p]*r and tol >= float(os.environ.get('PX_MIN_F32', '1e-5')))]
    coste = {c: VELOC[str(B)][f'{c[0]}/{c[1]}'] for c in cand}
    back, rung = min(coste, key=coste.get); be = BACK[back]
    escalera = ['f32', 'f64'] if back == 'GPU' else ['f64']
    if os.environ.get('PX_F32') and tol >= UMBRAL['f32']*r: rung = 'f32'; escalera = ['f32', 'f64']   # pruebas: forzar 7 cifras (como la tarjeta)
    # colchon: tabla precalculada con la cadena LINEAL de solucion exacta (formula cerrada) -> sin corridas de prueba
    cush, nfb = colchon_tabla(tol); beta = os.environ.get('PX_CTL', 'EVO'); pc = False
    if GPU and back == 'GPU' and PC_OK and B >= 8192:   # paso por cadena: solo si ahorra >=10% de evaluaciones en una muestra
        S = SUB; Ys = y0(0, S)
        c0 = CADENA[0]; bloques(be, rung, Ys, 0, S, tol*cush, 0, 1, beta); cg = CADENA[0]-c0
        c0 = CADENA[0]; bloques(be, rung, Ys, 0, S, tol*cush, 0, 1, beta, pc=True); cc = CADENA[0]-c0
        pc = bool(cc <= .9*cg); log.append(f'muestra global={cg//S} porcadena={cc//S}')
    if FUSION and not pc and rung == 'f64':     # medido: en 7 cifras el bucle fusionado PIERDE precision (1e-4, 1e-6, 1e-7) -> solo 16 cifras
        try: return corre_fusion(back, rung, B, tol, cush, nfb, r, log)
        except Exception as ex: log.append(f'bucle fusionado no disponible ({type(ex).__name__}: {ex}); se usa el de la v3.7')
    return corre(be, back, rung, escalera, B, tol, cush, beta, nfb, r, log, pc)

TABLA = {0.001: (24.0, 140), 0.0001: (14.93, 128), 1e-05: (55.74, 182), 1e-06: (22.995, 256), 1e-07: (27.28, 286), 1e-08: (30.0, 288), 1e-09: (30.0, 384), 1e-10: (30.0, 393), 1e-11: (30.0, 510)}   # v3.6 (medido con 256 cadenas y 3 grupos de golpes): 1e-5 y 1e-7 x4, 1e-6 x3 (el error quedaba en ~10% de tol); 1e-4 x0.5 y 1e-3 x0.8 (quedaban en 69% y 54%, por encima del objetivo 50%)
# v3.4: objetivo 50% de lo pedido (antes 20%), medido: errores <= 51% de tol
def colchon_tabla(tol):
    """colchon y evaluaciones por bloque aprendidos con el problema EXACTO (calculado una vez con colchon_exacto)"""
    k = min(TABLA, key=lambda q: abs(np.log10(q)-np.log10(tol))); c, n = TABLA[k]
    return c*float(os.environ.get('PX_CMULT', '1')), n

def calibra(be, rung, Ys, S, tol, B):
    if B < 4*SUB and rung == 'f64':
        return colchon_exacto(tol), 'EVO', (10**6, False)     # problema pequeno: calibrar con la solucion exacta es mas barato
    n0 = NFEV[0]; ref = bloques(be, 'f64', Ys, 0, S, tol*1e-3, 0, 1)
    mejor = None
    for beta in (('I', 'PI', 'EVO') if B >= 4*SUB else ('EVO',)):
        n1 = NFEV[0]; LIM[0] = n1+3*(n1-n0)
        try: Yp = bloques(be, rung, Ys, 0, S, tol, 0, 1, beta)
        except Atasco: LIM[0] = 10**15; continue
        LIM[0] = 10**15; nf = NFEV[0]-n1; e = np.sqrt(np.mean((Yp-ref)**2))
        if mejor is None or nf < mejor[0]: mejor = (nf, beta, e)
    if mejor is None: return None, None, None
    nf0, beta, e = mejor
    cush = float(np.clip(.2*tol/max(e, 1e-300), .3, 20.)); pc = False
    if B >= 4*SUB and PC_OK:   # paso propio por cadena: se queda si cuesta casi lo mismo o si el global deja alguna cadena fuera
        c0 = CADENA[0]; Yg = bloques(be, rung, Ys, 0, S, tol*cush, 0, 1, beta); cg = CADENA[0]-c0
        c0 = CADENA[0]; Yc = bloques(be, rung, Ys, 0, S, tol*cush, 0, 1, beta, pc=True); cc = CADENA[0]-c0
        peor_g = np.sqrt(np.mean((Yg-ref)**2, 1)).max()
        pc = bool(cc <= 1.05*cg or peor_g > tol)
    return cush, beta, (nf0, pc)

def corre(be, back, rung, escalera, B, tol, cush, beta, nf0, r, log, pc=False):
    log.append(f'residuo={r:.1e} elige={back}/{rung} control={beta} colchon={cush:.2f} paso_por_cadena={pc}')
    # corrida con reglas PX v4, por tandas si no cabe en VRAM
    Bc = cabe('f64', B) if back == 'GPU' else B; Yf = []; cambios = []
    for a in range(0, B, Bc):
        b = min(B, a+Bc); Y = be.asarray(y0(a, b), RUNGS[rung][0]); base = escalera.index(rung)
        # NUCLEO COMUN (px_nucleo.h / espejo verificado px_nucleo.py): clase PRECISION, bloqueo 2 bloques, devolucion tras 3 sanos
        E = PxEstado([1.0], [base], [len(escalera)-1], [base], 2, 3, 1.0); MAPA[0] = None; CICLO5[0] = None
        for k in range(10):
            idx = E.nivel[0]; n1 = NFEV[0]
            LIM[0] = n1+8*nf0*(3 if idx > base else 1)  # presupuesto del bloque: si se pasa, el escalon esta atascado
            try:
                Yn = bloques(be, escalera[idx], Y, a, b, tol*cush, k, k+1, beta, mem=True, pc=pc, dev=True, h0=CICLO5[0] if k > 0 else None)
                LIM[0] = 10**15; Y = Yn
                acc, _ = E.decidir(0.5, [1.0], [1.0])          # bloque sano (con margen)
                if acc == -1: cambios.append(f'b{k}:baja->{escalera[E.nivel[0]]}')
            except Atasco:
                LIM[0] = 10**15
                acc, _ = E.decidir(float('inf'), [1.0], [1.0])  # fuera: el nucleo sube UNA clase
                if acc != 1: raise
                cambios.append(f'b{k}:sube->{escalera[E.nivel[0]]}')
                Y = bloques(be, escalera[E.nivel[0]], Y, a, b, tol*cush, k, k+1, beta, mem=True, pc=pc, dev=True, h0=CICLO5[0] if k > 0 else None)
        Yf.append(be.np(Y).astype(np.float64))     # solo el resultado final sale de la tarjeta
        if GPU: cp.get_default_memory_pool().free_all_blocks()
    Yf = np.concatenate(Yf)
    # Reviewer LI-X: 64 cadenas por camino independiente (16 cifras, sin colchon, controlador clasico)
    if B < int(os.environ.get('PX_REV_MIN', '8192')):
        log.append('reviewer omitido: con pocas cadenas costaria casi lo mismo que la corrida')
        return Yf, f'{back}/{rung}'+('/pc' if pc else ''), cush, 'NO_REVISADO'
    R = SUBR; Yr = bloques(BACK['GPU'] if GPU else BACK['CPU'], 'f64', y0(0, R), 0, R, tol*.1)   # v3.9: referencia 10x mas estricta (como la PX general)
    d = float(np.sqrt(np.mean((Yf[:R]-Yr)**2, 1)).max())   # v3.9: la PEOR cadena de la muestra (antes: el promedio, que escondio un 1.26x)
    dictamen = 'DENTRO' if d <= tol else ('INDETERMINADO' if d <= 3*tol else 'FUERA')
    if dictamen == 'FUERA':                                         # cuarentena: repetir en 16 cifras
        Yf = fijo('GPU' if GPU else 'CPU', 'f64', B, tol); cambios.append('CUARENTENA->f64')
    log.append(f'reviewer={d:.1e} {dictamen} cambios={";".join(cambios) or "-"}')
    return Yf, f'{back}/{rung}'+('/pc' if pc else ''), cush, dictamen

def main():
    global FUSION
    dev = cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if GPU else 'CPU'
    print('Dispositivo:', dev, flush=True)
    global PC_OK
    if GPU:
        print('nucleo:', BACK['GPU'].elige_nucleo(), flush=True)
        try:   # autocomprobacion: paso por cadena en la tarjeta == mismo calculo en el procesador
            a = bloques(BACK['GPU'], 'f64', y0(0, 4), 0, 4, 1e-6, 0, 1, pc=True); b = bloques(BACK['CPU'], 'f64', y0(0, 4), 0, 4, 1e-6, 0, 1, pc=True)
            d = float(np.abs(a-b).max()); PC_OK = d < 1e-9
            print(f'autocomprobacion paso por cadena: diferencia tarjeta/procesador {d:.1e} -> {"OK" if PC_OK else "FALLA, se desactiva"}', flush=True)
        except Exception as ex: PC_OK = False; print('paso por cadena desactivado:', ex, flush=True)
    print('columnas: dispositivo,cadenas,tol,modo,eleccion,colchon,dictamen,error_medio,error_peor_cadena,evaluaciones_por_cadena,segundos,hora_fin', flush=True)
    if GPU:
        for p in RUNGS: bloques(BACK['GPU'], p, y0(0, 64), 0, 64, 1e-3, 0, 1)   # compilar fuera del cronometro
    fn = 'px3_ref.npy' if GRUPO == 0 else f'px3_ref_g{GRUPO}.npy'
    if os.path.exists(fn): ref = np.load(fn)
    else:
        print('Referencia (256 cadenas, 16 cifras, tol 1e-13)...', flush=True)
        ref = bloques(BACK['GPU'] if GPU else BACK['CPU'], 'f64', y0(0, SUB), 0, SUB, 1e-13); np.save(fn, ref)
    be0 = BACK['GPU'] if GPU else BACK['CPU']
    print(f'residuo de precision 7 cifras: {residuo_precision(be0):.2e}', flush=True)
    out = open('px_v39_res.csv', 'a')
    sizes = [int(s) for s in os.environ.get('PX_B', '1,64,1024,8192,32768,131072' if GPU else '1,64').split(',')]
    for B in sizes:
        tols = (1e-3, 1e-5, 1e-7) if B > 65536 else (1e-3, 1e-5, 1e-7, 1e-9)
        if os.environ.get('PX_TOLS'): tols = tuple(float(x) for x in os.environ['PX_TOLS'].split(','))
        for tol in tols:
            n64 = None
            modos = [('GPU', 'f64'), ('GPU', 'f32'), ('GPU', 'f64/pc'), ('GPU', 'f32/pc')] if GPU else []
            if B <= 64: modos = [('CPU', 'f64')]+modos
            if not (8192 <= B <= 32768): modos = [m for m in modos if not m[1].endswith('/pc')]
            if not PC_OK: modos = [m for m in modos if not m[1].endswith('/pc')]
            if os.environ.get('PX_SOLO'): modos = []          # pruebas: solo la PX
            for back, rung in modos+[('PX', 'v3.9'), ('PX', 'v3.9-bucle')]:
                NFEV[0] = 0; CADENA[0] = 0; log = []
                LIM[0] = 3*n64 if (n64 and rung.startswith('f32')) else 10**15
                t0 = time.perf_counter()
                try:
                    if back == 'PX': FUSION = os.environ.get('PX_FUSION', '1') == '1' and rung == 'v3.9'; Y, elig, cush, dic = px3(B, tol, log)
                    else: Y = fijo(back, rung.split('/')[0], B, tol, pc=rung.endswith('/pc')); elig, cush, dic = f'{back}/{rung}', 1., '-'
                    if back == 'PX' and os.environ.get('PX_GUARDA'): np.save(f"Y_{os.environ['PX_GUARDA']}_{tol:g}.npy", Y)
                    n = min(SUB, B); e = f'{np.sqrt(np.mean((Y[:n]-ref[:n])**2)):.3e}'; peor = f'{np.sqrt(np.mean((Y[:n]-ref[:n])**2, 1)).max():.3e}'
                except Atasco: elig, cush, dic, e, peor = 'NO_TERMINA', 1., '-', 'nan', 'nan'
                LIM[0] = 10**15
                if GPU: cp.cuda.Stream.null.synchronize()
                sec = time.perf_counter()-t0
                if rung == 'f64' and back == 'GPU': n64 = NFEV[0]
                epc = CADENA[0]/B
                linea = f'{dev},{B},{tol:g},{back}/{rung},{elig},{cush:.2f},{dic},{e},{peor},{epc:.0f},{sec:.4f},{time.strftime("%H:%M:%S")}'
                print(linea+('  | '+' | '.join(log) if log else ''), flush=True); out.write(linea+'\n'); out.flush()
                if GPU: cp.get_default_memory_pool().free_all_blocks()

if __name__ == '__main__': main()
