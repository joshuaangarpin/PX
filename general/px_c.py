"""PX dirigida desde C99: compila px.c (con gcc en Linux, con zig en Windows) y le entrega la tarjeta (o el procesador)
como BACKEND. Toda la direccion (muestra, Reviewer, colchon, memoria, precision por sistema) corre en C;
Python solo hace de 'cable' entre la biblioteca C y CuPy.
Uso: python px_c.py   -> px_c_res.csv"""
import os, sys, ctypes, subprocess, time, shutil
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import px_general as G
from problemas import PROBLEMAS

def compilar():
    ext = '.dll' if os.name == 'nt' else '.so'; salida = os.path.join(AQUI, 'px'+ext)
    fuentes = [os.path.join(AQUI, 'px.c')]
    banderas = ['-std=c99', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-shared', '-I'+AQUI]
    if os.name == 'nt':
        # 1) el zig propio de Josh (o PX_ZIG); 2) si no esta, el zig que instala pip (ziglang)
        zig = os.environ.get('PX_ZIG', r'C:\Users\joshu\dev\zig-x86_64-windows-0.18.0-dev.349+d924f83bf\zig.exe')
        base = [zig] if os.path.isfile(zig) else [sys.executable, '-m', 'ziglang']
        cmd = base+['cc', '-target', 'x86_64-windows-gnu']+banderas+['-o', salida]+fuentes
    else:
        cmd = ['gcc']+banderas+['-fPIC', '-o', salida]+fuentes+['-lm']
    print('compilando el conductor C99:', ' '.join(os.path.basename(c) for c in cmd), flush=True)
    subprocess.check_call(cmd)
    return ctypes.CDLL(salida)

RESOLVER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int))
class Backend(ctypes.Structure): _fields_ = [('nombre', ctypes.c_char_p), ('resolver', RESOLVER), ('ctx', ctypes.c_void_p)]
class Memoria(ctypes.Structure): _fields_ = [('clave', ctypes.c_ulong*256), ('colchon', ctypes.c_double*256), ('n', ctypes.c_int)]
class Resultado(ctypes.Structure):
    _fields_ = [('dictamen', ctypes.c_int), ('repeticiones', ctypes.c_int), ('precision', ctypes.c_int), ('subieron_a_16', ctypes.c_int),
                ('colchon', ctypes.c_double), ('error_reviewer', ctypes.c_double), ('umbral', ctypes.c_double), ('paso_inicial', ctypes.c_double), ('prueba', ctypes.c_int), ('evaluaciones', ctypes.c_longlong)]
class Buffers(ctypes.Structure):
    _fields_ = [('Y', ctypes.POINTER(ctypes.c_double)), ('st', ctypes.POINTER(ctypes.c_int)), ('Ref', ctypes.POINTER(ctypes.c_double)),
                ('stR', ctypes.POINTER(ctypes.c_int)), ('idx', ctypes.POINTER(ctypes.c_int)), ('rtol', ctypes.POINTER(ctypes.c_double)),
                ('Ytmp', ctypes.POINTER(ctypes.c_double)), ('sttmp', ctypes.POINTER(ctypes.c_int))]
DICT = {0: 'DENTRO', 1: 'INDETERMINADO', 2: 'FUERA', 3: 'REFERENCIA_INCOMPLETA'}

def dirigir(lib, be_py, nombre, pb, Y0, P, tol, memo, m=32):
    S, nv = Y0.shape
    def cb(ctx, n, idx, rtol, prec, maxpasos, umbral, prueba, h0, Yout, st):
        ii = np.ctypeslib.as_array(idx, (n,)).copy(); rt = np.ctypeslib.as_array(rtol, (n,)).copy()
        Y, s = be_py.resolver(pb, np.float32 if prec == 32 else np.float64, Y0[ii], P[ii], pb['T0'], pb['T1'], rt, None, 1, maxpasos, umbral, prueba, h0)
        np.ctypeslib.as_array(Yout, (n, nv))[:] = Y; np.ctypeslib.as_array(st, (n, 4))[:] = s; return 0
    fcb = RESOLVER(cb); be = Backend(be_py.nombre.encode(), fcb, None)
    D, I = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    arr = dict(Y=np.zeros((S, nv)), st=np.zeros((S, 4), np.int32), Ref=np.zeros((m, nv)), stR=np.zeros((m, 4), np.int32),
               idx=np.zeros(S+m, np.int32), rtol=np.zeros(S+m), Ytmp=np.zeros((2*(S+m), nv)), sttmp=np.zeros((2*(S+m), 4), np.int32))
    b = Buffers(*[arr[k].ctypes.data_as(D if arr[k].dtype == np.float64 else I) for k in ('Y', 'st', 'Ref', 'stR', 'idx', 'rtol', 'Ytmp', 'sttmp')])
    lib.px_dirigir.restype = Resultado
    r = lib.px_dirigir(ctypes.byref(be), nombre.encode(), S, nv, ctypes.c_double(tol), m, ctypes.byref(memo), ctypes.byref(b))
    return arr['Y'], arr['st'], r

def main():
    lib = compilar()
    try: be = G.GPU(); dev = be.cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception as ex: be = G.CPUC(); dev = 'CPU (C99)'; print('sin tarjeta:', ex)
    print('Dispositivo:', dev, '| conductor: px.c (C99)', flush=True)
    memo = Memoria(); lib.px_memoria_carga(ctypes.byref(memo), b'px_memoria_c44.txt')
    S = int(os.environ.get('PXG_S', '20000' if be.nombre == 'GPU' else '128')); out = open('px_c_res.csv', 'a')
    print('columnas: problema,sistemas,tol,error_peor_vs_SciPy,evaluaciones_totales_por_sistema,precision,colchon,repeticiones,dictamen,segundos,umbral_rigidez,prueba_por_coste,paso_inicial,hora_fin', flush=True)
    for nombre, pb in PROBLEMAS.items():
        Y0 = pb['y0'](S); P = pb['params'](S); idx = np.linspace(0, S-1, 32).astype(int)
        fn = os.path.join(AQUI, f'pxg_ref_{nombre}_{S}.npy')
        if os.path.exists(fn): R = np.load(fn)
        else: R = G.referencia(pb, Y0[idx], P[idx]); np.save(fn, R)
        for tol in (1e-4, 1e-6, 1e-8):
            t0 = time.perf_counter(); Y, st, r = dirigir(lib, be, nombre, pb, Y0, P, tol, memo); sec = time.perf_counter()-t0
            e = G.error(Y[idx], R)
            linea = (f'{nombre},{S},{tol:g},{e:.2e},{r.evaluaciones/S:.0f},{r.precision},{r.colchon:.3f},{r.repeticiones},'
                     f'{DICT[r.dictamen]},{sec:.3f},{r.umbral:g},{r.prueba},{r.paso_inicial:g},{time.strftime("%H:%M:%S")}')
            print(linea, flush=True); out.write(linea+'\n'); out.flush()
    lib.px_memoria_guarda(ctypes.byref(memo), b'px_memoria_c44.txt')

if __name__ == '__main__': main()
