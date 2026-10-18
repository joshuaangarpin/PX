"""PX-CUDA v2: DOP853 con el calculo pesado escrito en C para la tarjeta (CUDA, via CuPy RawModule).
Cada etapa = 1 orden a la tarjeta (combina + fuerza fusionadas); el error = 1 orden con suma interna.
Escalones de precision: f64 (16 cifras), f32 (7 cifras), mix (estado 16 cifras, fuerza 7 cifras).
PX: prueba el bloque 0 en un subconjunto de 256 cadenas (error y n. de evaluaciones), mide la velocidad
real de cada escalon al tamano completo, y elige el MAS RAPIDO que cumple; calibra el colchon.
Uso: python px_cuda.py      (escribe px_cuda_res.csv)   PX_B=1024,8192 para cambiar tamanos.
"""
import sys, time, os
import numpy as np
from scipy.integrate._ivp import dop853_coefficients as C
import cupy as cp

N, G, NS, SUB = 256, .6, C.N_STAGES, 256
SRC = r'''
#define NN 256
#define GAM 0.6
typedef TT T; typedef FF F;
__device__ __forceinline__ T comb(const T* y,const T* K,const T* a,int s,T h,long long off,long long stride){
  T r=y[off]; for(int k=0;k<s;k++){T c=a[k]; if(c!=(T)0) r+=h*c*K[k*stride+off];} return r;}
extern "C" __global__ void stage(const T* y,const T* K,const T* A,int s,T h,T* Ko,T* yo,int w,int B){
  long long idx=blockIdx.x*(long long)blockDim.x+threadIdx.x; if(idx>=(long long)B*NN) return;
  int b=(int)(idx/NN), i=(int)(idx%NN); long long base=(long long)b*2*NN, st=(long long)B*2*NN; const T* a=A+s*13;
  T x0=comb(y,K,a,s,h,base+i,st), v0=comb(y,K,a,s,h,base+NN+i,st), xm=0, xp=0;
  if(i>0) xm=comb(y,K,a,s,h,base+i-1,st);
  if(i<NN-1) xp=comb(y,K,a,s,h,base+i+1,st);
  F dl=(F)x0-(F)xm, dr=(F)xp-(F)x0;
  F acc=-(dl+dl*dl*dl)+(dr+dr*dr*dr)-(F)GAM*(F)v0;
  Ko[base+i]=v0; Ko[base+NN+i]=(T)acc;
  if(w){ yo[base+i]=x0; yo[base+NN+i]=v0; } }
extern "C" __global__ void err(const T* y,const T* yn,const T* K,const T* E5,const T* E3,double rtol,double atol,long long M,double* out){
  __shared__ double s5[256], s3[256]; long long idx=blockIdx.x*(long long)blockDim.x+threadIdx.x; double e5=0,e3=0;
  if(idx<M){ T a5=0,a3=0; for(int j=0;j<13;j++){T k=K[j*M+idx]; a5+=E5[j]*k; a3+=E3[j]*k;}
    double sc=atol+fmax(fabs((double)y[idx]),fabs((double)yn[idx]))*rtol; e5=(double)a5/sc; e3=(double)a3/sc; }
  s5[threadIdx.x]=e5*e5; s3[threadIdx.x]=e3*e3; __syncthreads();
  for(int w=blockDim.x/2;w>0;w>>=1){ if(threadIdx.x<w){s5[threadIdx.x]+=s5[threadIdx.x+w]; s3[threadIdx.x]+=s3[threadIdx.x+w];} __syncthreads(); }
  if(threadIdx.x==0){ atomicAdd(out,s5[0]); atomicAdd(out+1,s3[0]); } }
'''
TIPOS = {'f64': ('double', 'double', np.float64), 'f32': ('float', 'float', np.float32), 'mix': ('double', 'float', np.float64)}
MOD = {}
def modulo(prec):
    if prec not in MOD:
        T, F, dt = TIPOS[prec]
        m = cp.RawModule(code=SRC.replace('TT', T).replace('FF', F), options=('-std=c++11',))
        Am = np.zeros((13, 13)); Am[:NS, :NS] = C.A[:NS, :NS]; Am[NS, :NS] = C.B
        MOD[prec] = (m.get_function('stage'), m.get_function('err'), cp.asarray(Am, dt),
                     cp.asarray(C.E5, dt), cp.asarray(C.E3, dt), dt)
    return MOD[prec]

class Atasco(Exception): pass
NFEV = [0]; LIM = [10**12]

def dop853(y, t0, t1, rtol, atol, prec, h=None):
    stg, er, A, E5, E3, dt = modulo(prec); B = y.shape[0]; M = y.size
    K = cp.zeros((13,)+y.shape, dt); yn = cp.empty_like(y); out = cp.zeros(2, cp.float64)
    gs, ge = ((B*N+255)//256,), ((M+255)//256,)
    stg(gs, (256,), (y, K, A, np.int32(0), dt(0), K[0], yn, np.int32(0), np.int32(B))); NFEV[0] += 1   # f(y)
    t = t0; h = h or .01; hs = []
    while t < t1:
        rej = False
        while True:
            if NFEV[0] > LIM[0]: raise Atasco()
            tn = min(t+h, t1); h = tn-t; hh = dt(h)
            for s in range(1, NS): stg(gs, (256,), (y, K, A, np.int32(s), hh, K[s], yn, np.int32(0), np.int32(B)))
            stg(gs, (256,), (y, K, A, np.int32(NS), hh, K[NS], yn, np.int32(1), np.int32(B))); NFEV[0] += NS
            out.fill(0); er(ge, (256,), (y, yn, K, E5, E3, np.float64(rtol), np.float64(atol), np.int64(M), out))
            s5, s3 = out.get()
            en = 0. if s5 == 0 and s3 == 0 else h*s5/np.sqrt((s5+.01*s3)*M)
            if not np.isfinite(en): en = 1e10
            if en < 1:
                fac = 10. if en == 0 else min(10., .9*en**(-1/8))
                if rej: fac = min(1., fac)
                t = tn; y, yn = yn, y; K[0] = K[NS]; hs.append(h); h *= fac; break
            h *= max(.2, .9*en**(-1/8)); rej = True
    return y, hs

rng = np.random.default_rng(0); BMAX = 65536
i_ = np.arange(N); c_ = .25*(N-1); z_ = (i_-c_)/5; g_ = np.exp(-.5*z_*z_)
Y0B = np.r_[.18*g_*np.cos(.55*(i_-c_)), .08*g_*np.sin(.55*(i_-c_))]
PROF = np.exp(-.5*((i_-64)/3.)**2)*np.cos(.8*(i_-64))
AMPS = .8+.4*rng.random((10, BMAX)); ESC = .9+.2*rng.random(BMAX)
def y0(B):
    Y = np.tile(Y0B, (B, 1)); Y[:, :N] *= ESC[:B, None]; return Y

def run(B, tol, prec, blocks=range(10), mem=False, y=None):
    dt = TIPOS[prec][2]; y = cp.asarray(y0(B), dt) if y is None else y; P = cp.asarray(PROF, dt); h = None
    for k in blocks:
        y, hs = dop853(y, 10.*k, 10.*k+10, tol, tol*1e-3, prec, h if mem else None)
        if mem and len(hs) > 4: h = float(np.mean(hs[2:4]))
        if k < 9: y[:, N:] += cp.asarray(AMPS[k+1, :B], dt)[:, None]*P
    return y
def err(y, ref): n = min(SUB, y.shape[0]); return float(np.sqrt(np.mean((cp.asnumpy(y[:n]).astype(np.float64)-ref[:n])**2)))

def t_eval(B, prec, reps=40):
    """segundos por evaluacion de la fuerza a tamano completo (velocidad real del escalon)"""
    stg, er, A, E5, E3, dt = modulo(prec); y = cp.asarray(y0(B), dt); K = cp.zeros((13,)+y.shape, dt)
    gs = ((B*N+255)//256,); cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter()
    for r in range(reps): stg(gs, (256,), (y, K, A, np.int32(1+r % 11), dt(.01), K[1+r % 11], y, np.int32(0), np.int32(B)))
    cp.cuda.Stream.null.synchronize(); return (time.perf_counter()-t0)/reps

def px(B, tol):
    yr = run(SUB, tol*1e-3, 'f64', blocks=[0]); r0 = cp.asnumpy(yr)
    mejor = None; lim0 = 3*NFEV[0]
    for prec in ('f32', 'mix', 'f64'):
        n0 = NFEV[0]; LIM[0] = n0+lim0
        try: e = err(run(SUB, tol, prec, blocks=[0]), r0)
        except Atasco: LIM[0] = 10**12; continue
        LIM[0] = 10**12; nf = NFEV[0]-n0
        if e <= .5*tol or prec == 'f64':
            coste = nf*t_eval(B, prec)
            if mejor is None or coste < mejor[0]: mejor = (coste, prec, e)
    _, prec, e = mejor
    cush = float(np.clip(.2*tol/max(e, 1e-300), .3, 20.)) if prec != 'f32' else 1.
    return run(B, tol*cush, prec, mem=True), prec, cush

def main():
    dev = cp.cuda.runtime.getDeviceProperties(0)['name'].decode(); print('Dispositivo:', dev, flush=True)
    for p in TIPOS: run(SUB, 1e-3, p, blocks=[0])          # compilar los nucleos fuera del cronometro
    fn = 'pxc_ref.npy'
    if os.path.exists(fn): ref = np.load(fn)
    else:
        print('Referencia (256 cadenas, f64, tol 1e-13)...', flush=True)
        ref = cp.asnumpy(run(SUB, 1e-13, 'f64')); np.save(fn, ref)
    TB = int(os.environ.get('PX_TB', '32768'))
    for p in TIPOS: print(f'velocidad {p}: B={TB} -> {t_eval(TB, p)*1e3:.2f} ms por evaluacion', flush=True)
    out = open('px_cuda_res.csv', 'a')
    for B in [int(s) for s in os.environ.get('PX_B', '1024,8192,32768').split(',')]:
        for tol in (1e-3, 1e-5, 1e-7, 1e-9):
            n64 = None
            for modo in ('f64', 'f32', 'mix', 'px'):
                NFEV[0] = 0; LIM[0] = 3*n64 if modo in ('f32', 'mix') else 10**12
                cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter()
                try:
                    if modo == 'px': y, elig, cush = px(B, tol)
                    else: y = run(B, tol, modo); elig, cush = modo, 1.
                    e = f'{err(y, ref):.3e}'
                except Atasco: elig, cush, e = 'NO_TERMINA', 1., 'nan'
                LIM[0] = 10**12; cp.cuda.Stream.null.synchronize(); sec = time.perf_counter()-t0
                if modo == 'f64': n64 = NFEV[0]
                linea = f'{dev},CUDA,{B},{tol:g},{modo},{elig},{cush:.2f},{e},{NFEV[0]},{sec:.4f}'
                print(linea, flush=True); out.write(linea+'\n'); out.flush()
                cp.get_default_memory_pool().free_all_blocks()

if __name__ == '__main__': main()
