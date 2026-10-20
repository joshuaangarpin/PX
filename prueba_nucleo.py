"""Verifica que el espejo Python y el nucleo C99 toman EXACTAMENTE las mismas decisiones (200 000 decisiones al azar)."""
import ctypes, subprocess, numpy as np
from px_nucleo import PxEstado
open('/tmp/pxn.c','w').write('#include "px_nucleo.h"\n'+r'''
static px_estado E;
void ini(int n,const double*c,const int*a,const int*b,const int*z,int N,int K,double r){px_init(&E,n,c,a,b,z,N,K,r);}
int dec(double d,const double*ct,const double*cf,int*c){*c=-1;return px_decidir(&E,d,ct,cf,c);}
void niv(int*o){for(int i=0;i<E.n;i++)o[i]=E.nivel[i];}''')
subprocess.check_call(['gcc','-std=c99','-Wall','-Wextra','-pedantic','-O2','-shared','-fPIC','-I.','-o','/tmp/pxn.so','/tmp/pxn.c'])
L=ctypes.CDLL('/tmp/pxn.so'); rng=np.random.default_rng(7); D=ctypes.POINTER(ctypes.c_double); I=ctypes.POINTER(ctypes.c_int)
fallos=0; total=0
for prueba in range(400):
    n=int(rng.integers(1,6)); coste=rng.random(n)+.1; nmin=rng.integers(0,2,n); nmax=nmin+rng.integers(1,4,n); n0=nmin.copy()
    N=int(rng.integers(0,4)); K=int(rng.integers(1,5)); r=float(rng.choice([.3,.5,1.0]))
    c=np.ascontiguousarray(coste); a=np.ascontiguousarray(nmin,np.int32); b=np.ascontiguousarray(nmax,np.int32); z=np.ascontiguousarray(n0,np.int32)
    L.ini(n,c.ctypes.data_as(D),a.ctypes.data_as(I),b.ctypes.data_as(I),z.ctypes.data_as(I),N,K,ctypes.c_double(r))
    P=PxEstado(list(coste),list(nmin),list(nmax),list(n0),N,K,r)
    for paso in range(500):
        d=float(rng.choice([rng.random()*.5, rng.random()*3, r, 1.0, float('nan')]))
        ct=np.ascontiguousarray(rng.random(n)); cf=np.ascontiguousarray(rng.integers(0,2,n).astype(float))
        cc=ctypes.c_int(); acc=L.dec(ctypes.c_double(d),ct.ctypes.data_as(D),cf.ctypes.data_as(D),ctypes.byref(cc))
        ap,cp_=P.decidir(d,list(ct),list(cf)); o=np.zeros(n,np.int32); L.niv(o.ctypes.data_as(I))
        total+=1
        if acc!=ap or (acc!=0 and cc.value!=cp_) or list(o)!=P.nivel: fallos+=1
print(f'decisiones comparadas: {total}, diferencias C vs Python: {fallos}')
