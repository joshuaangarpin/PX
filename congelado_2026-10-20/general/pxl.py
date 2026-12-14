"""PXL — el lenguaje de la PX (prototipo).
Escribes el problema en palabras sencillas; PXL lo traduce a C99/CUDA C para la PX y calcula SOLO la derivada EXACTA
(el Jacobiano) de tus ecuaciones, para que los motores implicitos no tengan que aproximarla.

Ejemplo (robertson.pxl):
    problema robertson
    variables  y1 = 1, y2 = 0, y3 = 0
    parametro  k1 entre 0.02 y 0.08          # cada sistema recibe un valor al azar en ese rango
    parametro  mu log entre 1 y 1000         # al azar en escala logaritmica
    parametro  g = 9.81                      # fijo
    tiempo     de 0 a 40
    d y1 = -k1*y1 + 1e4*y2*y3
    d y2 =  k1*y1 - 1e4*y2*y3 - 3e7*y2^2
    d y3 =  3e7*y2^2
    tolerancia 1e-6
    tolerancia_absoluta 1e-12                # opcional: para variables que tienden a cero
    importancia alta
Funciones: sin cos tan exp log sqrt tanh abs max(a,b) min(a,b) ; potencia con ^ ; la variable de tiempo se llama t.
Problemas grandes (v2): constante N = 12 ; vector u de 1 a N = 1 + 0.5*sin(pi*i/(N+1)) ; borde u = 1 ;
    para i de 1 a N
      d u[i] = a*(u[i-1] - 2*u[i] + u[i+1])
    fin
Uso: from pxl import cargar ; pb = cargar('robertson.pxl')  -> mismo formato que problemas.py (lo usan px_general y px_c)"""
import ast, re, math, hashlib
import numpy as np

class ErrorPXL(Exception): pass

# ------------------------------------------------------------------ expresiones: arbol propio (sin bibliotecas)
# nodo = ('num', v) | ('var', nombre) | ('+', a, b) | ('-', a, b) | ('*', a, b) | ('/', a, b) | ('^', a, b) | ('neg', a) | ('fn', nombre, a)
FUNCS = {'sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'tanh', 'abs'}
def a_arbol(texto, nombres, linea):
    try: m = ast.parse(texto.replace('^', '**'), mode='eval').body
    except SyntaxError as e: raise ErrorPXL(f'linea {linea}: no entiendo la expresion "{texto}" ({e.msg})')
    def r(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return ('num', float(n.value))
        if isinstance(n, ast.Name):
            if n.id not in nombres: raise ErrorPXL(f'linea {linea}: "{n.id}" no esta definido (ni variable, ni parametro, ni t)')
            return ('var', n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return ('neg', r(n.operand))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd): return r(n.operand)
        if isinstance(n, ast.BinOp):
            op = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.Pow: '^'}.get(type(n.op))
            if op: return (op, r(n.left), r(n.right))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ('max', 'min') and len(n.args) == 2:
            return (n.func.id, r(n.args[0]), r(n.args[1]))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS and len(n.args) == 1:
            return ('fn', n.func.id, r(n.args[0]))
        raise ErrorPXL(f'linea {linea}: no se usar "{ast.unparse(n)}" (solo + - * / ^ y {", ".join(sorted(FUNCS))})')
    return r(m)

def num(v): return ('num', float(v))
def es(n, v): return n[0] == 'num' and n[1] == v
def simp(n):
    """simplifica lo obvio: 0*x, 1*x, x+0, constantes"""
    k = n[0]
    if k in ('num', 'var'): return n
    if k == 'neg':
        a = simp(n[1]); return num(-a[1]) if a[0] == 'num' else (a[1] if a[0] == 'neg' else ('neg', a))
    if k == 'fn':
        a = simp(n[2])
        if a[0] == 'num' and n[1] != 'abs': return num(getattr(math, n[1])(a[1]))
        return ('fn', n[1], a)
    if k == 'si':
        return ('si', simp(n[1]), simp(n[2]), simp(n[3]))
    a, b = simp(n[1]), simp(n[2])
    if k in ('max', 'min'):
        if a[0] == 'num' and b[0] == 'num': return num(max(a[1], b[1]) if k == 'max' else min(a[1], b[1]))
        return (k, a, b)
    if a[0] == 'num' and b[0] == 'num':
        x, y = a[1], b[1]
        if k == '/' and y == 0: return (k, a, b)                     # no se pliega: que lo vea el usuario en ejecucion
        if k == '^' and (x == 0 and y < 0 or x < 0 and not float(y).is_integer()): return (k, a, b)
        return num({'+': lambda: x+y, '-': lambda: x-y, '*': lambda: x*y, '/': lambda: x/y, '^': lambda: x**y}[k]())
    if k == '+':
        if es(a, 0): return b
        if es(b, 0): return a
    if k == '-':
        if es(b, 0): return a
        if es(a, 0): return simp(('neg', b))
    if k == '*':
        if es(a, 0) or es(b, 0): return num(0)
        if es(a, 1): return b
        if es(b, 1): return a
        if es(a, -1): return simp(('neg', b))
    if k == '/':
        if es(a, 0): return num(0)
        if es(b, 1): return a
    if k == '^':
        if es(b, 0): return num(1)
        if es(b, 1): return a
    return (k, a, b)

def deriva(n, x):
    """derivada exacta de la expresion n respecto a la variable x"""
    k = n[0]
    if k == 'num': return num(0)
    if k == 'var': return num(1 if n[1] == x else 0)
    if k == 'neg': return ('neg', deriva(n[1], x))
    if k in '+-': return (k, deriva(n[1], x), deriva(n[2], x))
    if k == '*': a, b = n[1], n[2]; return ('+', ('*', deriva(a, x), b), ('*', a, deriva(b, x)))
    if k == '/': a, b = n[1], n[2]; return ('/', ('-', ('*', deriva(a, x), b), ('*', a, deriva(b, x))), ('^', b, num(2)))
    if k == '^':
        a, b = n[1], n[2]
        if b[0] == 'num': return ('*', ('*', b, ('^', a, num(b[1]-1))), deriva(a, x))
        return ('*', n, ('+', ('*', deriva(b, x), ('fn', 'log', a)), ('/', ('*', b, deriva(a, x)), a)))
    if k in ('max', 'min'):   # derivada del lado que gana (en el empate se toma el primero)
        a, b = n[1], n[2]; c = ('-', a, b) if k == 'max' else ('-', b, a)
        return ('si', c, deriva(a, x), deriva(b, x))
    if k == 'si':
        return ('si', n[1], deriva(n[2], x), deriva(n[3], x))
    if k == 'fn':
        f, a = n[1], n[2]; da = deriva(a, x)
        d = {'sin': ('fn', 'cos', a), 'cos': ('neg', ('fn', 'sin', a)), 'exp': n, 'log': ('/', num(1), a),
             'tan': ('+', num(1), ('^', ('fn', 'tan', a), num(2))), 'sqrt': ('/', num(.5), n),
             'tanh': ('-', num(1), ('^', n, num(2))), 'abs': ('/', a, ('fn', 'abs', a))}[f]
        if f == 'sqrt':   # v4.6: en sqrt(0) la derivada no existe; para u <= 0 se toma 0 (lado de max(0,..)); antes daba NaN
            return ('si', ('neg', a), num(0), ('*', d, da))
        return ('*', d, da)
    raise ErrorPXL(f'no se derivar {k}')

def a_c(n, mapa):
    """arbol -> texto C (valido en C99 y en la tarjeta); los numeros se escriben como (T) para 7 o 16 cifras"""
    k = n[0]
    if k == 'num': return f'(T)({n[1]!r})'
    if k == 'var': return mapa[n[1]]
    if k == 'neg': return f'(-{a_c(n[1], mapa)})'
    if k == 'fn': return f'{"fabs" if n[1] == "abs" else n[1]}({a_c(n[2], mapa)})'
    if k in ('max', 'min'): return f'f{k}({a_c(n[1], mapa)},{a_c(n[2], mapa)})'
    if k == 'si': return f'((({a_c(n[1], mapa)})>=0)?({a_c(n[2], mapa)}):({a_c(n[3], mapa)}))'
    if k == '^':
        b = n[2]
        if b[0] == 'num' and b[1] in (2.0, 3.0):
            s = a_c(n[1], mapa); return f'(({s})*({s}))' if b[1] == 2 else f'(({s})*({s})*({s}))'
        return f'pow({a_c(n[1], mapa)},{a_c(b, mapa)})'
    return f'({a_c(n[1], mapa)}{k}{a_c(n[2], mapa)})'

def a_py(n):
    k = n[0]
    if k == 'num': return repr(n[1])
    if k == 'var': return n[1]
    if k == 'neg': return f'(-{a_py(n[1])})'
    if k == 'fn': return f'np.{"abs" if n[1] == "abs" else n[1]}({a_py(n[2])})'
    if k in ('max', 'min'): return f'np.{"maximum" if k == "max" else "minimum"}({a_py(n[1])},{a_py(n[2])})'
    if k == 'si': return f'np.where(({a_py(n[1])})>=0,{a_py(n[2])},{a_py(n[3])})'
    return f'({a_py(n[1])}{"**" if k == "^" else k}{a_py(n[2])})'


# ------------------------------------------------------------------ bucles y vectores (se expanden antes de leer)
def expandir(texto, origen='?'):
    """constante N = 12 ; vector u de 1 a N = expr(i) ; borde u = 1 ; para i de 1 a N ... fin  ->  lineas normales de PXL"""
    consts, vect, bordes, salida = {}, {}, {}, []
    lineas = [(i, l.split('#')[0].rstrip()) for i, l in enumerate(texto.splitlines(), 1)]
    def num_expr(e, extra, i):
        try: return eval(e, {'__builtins__': {}, **{f: getattr(math, f) for f in ('sin', 'cos', 'exp', 'log', 'sqrt', 'tan', 'tanh')}, 'pi': math.pi}, {**consts, **extra})
        except Exception as ex: raise ErrorPXL(f'linea {i}: no puedo calcular "{e}" ({ex})')
    def subs(l, extra, i):
        def idx(m):
            nombre, e = m.group(1), m.group(2)
            if nombre not in vect: raise ErrorPXL(f'linea {i}: "{nombre}" no es un vector (usa "vector {nombre} de A a B = ...")')
            k = num_expr(e, extra, i)
            if float(k) != int(k): raise ErrorPXL(f'linea {i}: el indice de {nombre} no es entero ({k})')
            k = int(k); a, b = vect[nombre]
            if a <= k <= b: return f'{nombre}{k}'
            if nombre in bordes: return f'({bordes[nombre]})'
            raise ErrorPXL(f'linea {i}: {nombre}[{k}] esta fuera de {a}..{b} y no hay "borde {nombre} = ..."')
        l = re.sub(r'([A-Za-z_]\w*)\[([^\]]+)\]', idx, l)
        for k, v in {**consts, **extra}.items(): l = re.sub(rf'\b{k}\b', f'({v!r})', l)
        return l
    j = 0
    while j < len(lineas):
        i, l = lineas[j]; t = l.strip(); j += 1
        m = re.fullmatch(r'constante\s+([A-Za-z_]\w*)\s*=\s*(.+)', t)
        if m: consts[m.group(1)] = num_expr(m.group(2), {}, i); continue
        m = re.fullmatch(r'vector\s+([A-Za-z_]\w*)\s+de\s+(.+?)\s+a\s+(.+?)\s*=\s*(.+)', t)
        if m:
            a, b = int(num_expr(m.group(2), {}, i)), int(num_expr(m.group(3), {}, i)); vect[m.group(1)] = (a, b)
            vals = [num_expr(m.group(4), {'i': k}, i) for k in range(a, b+1)]
            salida.append((i, 'variables ' + ', '.join(f'{m.group(1)}{k} = {float(v)!r}' for k, v in zip(range(a, b+1), vals)))); continue
        m = re.fullmatch(r'borde\s+([A-Za-z_]\w*)\s*=\s*(.+)', t)
        if m: bordes[m.group(1)] = m.group(2); continue
        m = re.fullmatch(r'para\s+([A-Za-z_]\w*)\s+de\s+(.+?)\s+a\s+(.+)', t)
        if m:
            var, a, b = m.group(1), int(num_expr(m.group(2), {}, i)), int(num_expr(m.group(3), {}, i)); cuerpo = []
            while j < len(lineas) and lineas[j][1].strip() != 'fin': cuerpo.append(lineas[j]); j += 1
            if j >= len(lineas): raise ErrorPXL(f'linea {i}: falta "fin" para cerrar el "para"')
            j += 1
            for k in range(a, b+1):
                for ii, ll in cuerpo:
                    if ll.strip(): salida.append((ii, subs(ll.strip(), {var: k}, ii)))
            continue
        if t: salida.append((i, subs(t, {}, i)))
    return salida

# ------------------------------------------------------------------ el archivo .pxl
def leer(texto, origen='?'):
    d = dict(nombre=None, vars=[], ini=[], params=[], t0=None, t1=None, ecs={}, tol=None, atol=None, importancia='normal', sistemas=None,
             paquetes=None, parar=False, volumen=False)
    lineas = expandir(texto, origen)
    for i, l in lineas:
        p = l.split(None, 1); clave = p[0].lower(); resto = p[1] if len(p) > 1 else ''
        if clave == 'problema': d['nombre'] = resto.strip()
        elif clave == 'variables':
            for trozo in resto.split(','):
                m = re.fullmatch(r'\s*([A-Za-z_]\w*)\s*=\s*([-+0-9.eE]+)\s*', trozo)
                if not m: raise ErrorPXL(f'linea {i}: escribe las variables asi: "variables x = 1, v = 0"')
                d['vars'].append(m.group(1)); d['ini'].append(float(m.group(2)))
        elif clave == 'parametro':
            m = re.fullmatch(r'([A-Za-z_]\w*)\s+(log\s+)?entre\s+([-+0-9.eE]+)\s+y\s+([-+0-9.eE]+)', resto.strip())
            f = re.fullmatch(r'([A-Za-z_]\w*)\s*=\s*([-+0-9.eE]+)', resto.strip())
            if m: d['params'].append((m.group(1), 'log' if m.group(2) else 'lin', float(m.group(3)), float(m.group(4))))
            elif f: d['params'].append((f.group(1), 'fijo', float(f.group(2)), float(f.group(2))))
            else: raise ErrorPXL(f'linea {i}: escribe "parametro k entre 0.1 y 2", "parametro k log entre 1 y 1000" o "parametro k = 3"')
        elif clave == 'tiempo':
            m = re.fullmatch(r'de\s+([-+0-9.eE]+)\s+a\s+([-+0-9.eE]+)', resto.strip())
            if not m: raise ErrorPXL(f'linea {i}: escribe "tiempo de 0 a 10"')
            d['t0'], d['t1'] = float(m.group(1)), float(m.group(2))
        elif clave == 'd':
            m = re.fullmatch(r'([A-Za-z_]\w*)\s*=\s*(.+)', resto.strip())
            if not m: raise ErrorPXL(f'linea {i}: escribe "d x = expresion"')
            d['ecs'][m.group(1)] = (i, m.group(2))
        elif clave == 'tolerancia': d['tol'] = float(resto)
        elif clave == 'tolerancia_absoluta': d['atol'] = float(resto)
        elif clave == 'importancia': d['importancia'] = resto.strip().lower()
        elif clave == 'sistemas': d['sistemas'] = int(resto)
        elif clave == 'paquetes':     # v4.6: "paquetes x 10" -> un paquete por cada MEDIO CICLO de x (de un cruce por cero al siguiente)
            m = re.fullmatch(r'([A-Za-z_]\w*)\s+(\d+)', resto.strip())
            if not m: raise ErrorPXL(f'linea {i}: escribe "paquetes x 10" (variable que oscila y cuantos medios ciclos guardar)')
            d['paquetes'] = (m.group(1), int(m.group(2)))
        elif clave == 'parar_si_se_repite':   # "parar_si_se_repite" o "parar_si_se_repite 1e-6": dos paquetes seguidos iguales -> listo
            d['parar'] = float(resto) if resto.strip() else 1e-6
        elif clave == 'registrar_volumen': d['volumen'] = True
        else: raise ErrorPXL(f'linea {i}: no conozco la palabra "{p[0]}"')
    # comprobaciones antes de correr
    if not d['nombre']: raise ErrorPXL(f'{origen}: falta "problema NOMBRE"')
    if not d['vars']: raise ErrorPXL(f'{origen}: falta la linea "variables"')
    if d['t0'] is None: raise ErrorPXL(f'{origen}: falta "tiempo de A a B"')
    if d['t1'] <= d['t0']: raise ErrorPXL(f'{origen}: el tiempo final debe ser mayor que el inicial')
    for v in d['vars']:
        if v not in d['ecs']: raise ErrorPXL(f'{origen}: falta la ecuacion "d {v} = ..."')
    for v in d['ecs']:
        if v not in d['vars']: raise ErrorPXL(f'linea {d["ecs"][v][0]}: "{v}" no esta en la linea variables')
    nombres = set(d['vars']) | {p[0] for p in d['params']} | {'t'}
    rep = [x for x in d['vars']+[p[0] for p in d['params']] if (d['vars']+[p[0] for p in d['params']]).count(x) > 1]
    if rep or 't' in d['vars']: raise ErrorPXL(f'{origen}: nombres repetidos o reservados: {sorted(set(rep)) or ["t"]}')
    d['arb'] = [simp(a_arbol(d['ecs'][v][1], nombres, d['ecs'][v][0])) for v in d['vars']]
    if d['paquetes'] and d['paquetes'][0] not in d['vars']: raise ErrorPXL(f'{origen}: "paquetes {d["paquetes"][0]}": esa variable no existe')
    if d['volumen']:
        # v4.6: volumen de una nube de arranques (Liouville): d lnvol/dt = divergencia = suma de la diagonal de la derivada EXACTA
        div = None
        for v, a in zip(d['vars'], d['arb']):
            q = simp(deriva(a, v)); div = q if div is None else simp(('+', div, q))
        d['vars'].append('lnvol'); d['ini'].append(0.0); d['arb'].append(div)
    return d

def usa_t(n):
    if n[0] == 'var': return n[1] == 't'
    return any(usa_t(c) for c in n[1:] if isinstance(c, tuple))

def traducir(d, jac_exacto=True):
    """-> diccionario de problema igual que problemas.py (+ 'JAC': codigo C del Jacobiano exacto)"""
    V, Pn = d['vars'], [p[0] for p in d['params']]; nv, npar = len(V), max(1, len(Pn))
    dep_t = any(usa_t(a) for a in d['arb'])
    mapa = {v: f'y[{i}]' for i, v in enumerate(V)}; mapa.update({p: f'p[{k}]' for k, p in enumerate(Pn)}); mapa['t'] = 't'
    rhs = '\n'.join(f'    dy[{i}] = {a_c(a, mapa)};' for i, a in enumerate(d['arb']))
    # v4.5: PUNTOS DE QUIEBRE. max(a,b) y min(a,b) cambian de rama cuando a-b cruza cero; ahi la ecuacion tiene una esquina
    # (en LI-1: sqrt(max(0, ...))) y el estimador de error de un metodo de orden alto no la ve. Se le pasa al motor la lista
    # de esas funciones a-b para que acorte el paso y cruce cada esquina con un paso diminuto.
    quiebres = []
    def junta(n):
        if isinstance(n, tuple):
            if n[0] in ('max', 'min') and len(n) == 3:
                g = simp(('-', n[1], n[2]))
                if g[0] != 'num' and a_c(g, mapa) not in [a_c(q, mapa) for q in quiebres]: quiebres.append(g)
            for c in n[1:]: junta(c)
    for a in d['arb']: junta(a)
    jac = None
    if jac_exacto:
        cols = V+(['t'] if dep_t else []); N = len(cols); lin = []
        for i, a in enumerate(d['arb']):
            for j, x in enumerate(cols):
                dd = simp(deriva(a, x))
                lin.append(f'  J[{i}][{j}] = {a_c(dd, mapa)};' if not es(dd, 0) else f'  J[{i}][{j}] = (T)0;')
        if dep_t: lin += [f'  J[{nv}][{j}] = (T)0;' for j in range(N)]       # fila del reloj: dt/dt = 1 no depende de nada
        jac = ('__device__ __forceinline__ void jac_exacto(T t_, const T* y, const T* p, T J[NV][NV]){ (void)t_;'
               + (f' T t = y[{nv}];' if dep_t else ' T t = t_; (void)t;') + '\n' + '\n'.join(lin) + ' }')
    fpy = eval('lambda t, Y, P: [' + ', '.join(a_py(a) for a in d['arb']) + ']', {'np': np},
               {}) if False else None
    cuerpo = ', '.join(a_py(a) for a in d['arb'])
    asign = ''.join(f'{v}=Y[{i}];' for i, v in enumerate(V)) + ''.join(f'{p}=P[{k}];' for k, p in enumerate(Pn))
    ns = {'np': np}; exec(f'def f(t, Y, P):\n    {asign}\n    return [{cuerpo}]', ns)
    semilla = int(hashlib.md5(d['nombre'].encode()).hexdigest()[:8], 16)
    def params(S):
        r = np.random.default_rng(semilla); cols = []
        for nombre, tipo, a, b in d['params']:
            u = r.random(S)
            cols.append(a+(b-a)*u if tipo == 'lin' else (np.exp(np.log(a)+(np.log(b)-np.log(a))*u) if tipo == 'log' else np.full(S, a)))
        return np.array(cols).T if cols else np.zeros((S, 1))
    pb = dict(NV=nv, NP=npar, T0=d['t0'], T1=d['t1'], RHS=rhs, RHS_PY=ns['f'],
              y0=lambda S: np.tile(d['ini'], (S, 1)), params=params, NOMBRE=d['nombre'],
              TOL=d['tol'], ATOL=d['atol'], IMPORTANCIA=d['importancia'], SISTEMAS=d['sistemas'])
    if dep_t: pb['DEPENDE_T'] = True
    if d.get('paquetes'):
        pb['PKV'] = V.index(d['paquetes'][0]); pb['NPK'] = d['paquetes'][1]; pb['PKPARA'] = int(bool(d['parar'])); pb['PKREP'] = float(d['parar'] or 1e-6)
        pb['PKVOL'] = V.index('lnvol') if 'lnvol' in V else -1
    if quiebres:
        pb['NSW'] = len(quiebres)
        pb['SW'] = ('__device__ __forceinline__ void sw(T t, const T* y, const T* p, double* g){ (void)t; (void)p;\n'
                    + '\n'.join(f'  g[{k}] = (double)({a_c(q, mapa)});' for k, q in enumerate(quiebres)) + ' }')
    if jac: pb['JAC'] = jac
    return pb

def cargar(archivo, jac_exacto=True):
    texto = open(archivo, encoding='utf-8').read()
    return traducir(leer(texto, archivo), jac_exacto)

if __name__ == '__main__':
    import sys
    for a in sys.argv[1:]:
        try:
            pb = cargar(a); print(f'== {a}: {pb["NOMBRE"]} ({pb["NV"]} variables, depende de t: {bool(pb.get("DEPENDE_T"))})')
            print(pb['RHS']); print(pb['JAC'])
        except ErrorPXL as e: print(f'ERROR en {a}: {e}')
