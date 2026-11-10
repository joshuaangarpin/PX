"""PX-IA: describes un problema con palabras; una IA LOCAL (Ollama, en tu PC) escribe las ecuaciones en PXL;
la PX las revisa, las convierte en motor (codigo C99 / tarjeta), las resuelve y las compara con SciPy.
Nada se guarda en la biblioteca sin que tu escribas APROBAR.

Uso:
  python px_ia.py "un tanque cilindrico de 2 m de alto se vacia por un agujero en el fondo"
  python px_ia.py --archivo descripcion.txt   [--tol 1e-6] [--sistemas 2000] [--modelo qwen3:4b-instruct]

Reparto del trabajo (como en la Central LTI: la IA solo PROPONE):
  IA (Ollama)  -> escribe el problema en PXL y lo corrige si PXL marca un error (hasta 4 intentos)
  PXL          -> revisa el texto y genera el motor: ecuaciones + derivada exacta en C99
  PX           -> resuelve todos los sistemas en la tarjeta (o el procesador) con su Reviewer
  Verificador  -> valores iniciales finitos, sin explosiones, y comparacion con SciPy (independiente de la PX)
  Tu           -> lees las ecuaciones (la PX comprueba los NUMEROS, no si la fisica es la correcta) y apruebas
Resultado: propuestas/<nombre>.pxl, propuestas/motor_<nombre>.c y px_ia_registro.txt; con APROBAR, tambien ejemplos/<nombre>.pxl"""
import os, sys, re, json, time, argparse, urllib.request
import numpy as np, warnings
warnings.filterwarnings('ignore')
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import px_general as G
import pxl
from pxl import ErrorPXL

URL = os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434')
PREFERIDOS = ('qwen3:4b-instruct', 'qwen3:8b', 'qwen3:4b', 'qwen2.5-coder:7b')   # qwen3:4b-instruct paso la prueba de memoria del 20 oct

GUIA = """Eres el asistente de la PX. Conviertes la descripcion de un problema en un archivo PXL: un sistema de ecuaciones
diferenciales ordinarias (dx/dt = ...). Responde SOLO con el archivo PXL, sin explicaciones, sin ``` y sin texto extra.

Reglas de PXL:
- primera linea:  problema NOMBRE            (una palabra, sin acentos ni espacios)
- variables  x = 1, v = 0                  (cada variable con su valor inicial; nombres cortos sin acentos)
- parametro  k entre 0.5 y 2               (cada sistema recibe un valor al azar en el rango: la PX resuelve miles a la vez)
  parametro  mu log entre 1 y 1000         (al azar en escala logaritmica)
  parametro  g = 9.81                      (fijo)
- tiempo     de 0 a 10
- una linea por variable:  d x = expresion    (la derivada de x respecto al tiempo)
- funciones: sin cos tan exp log sqrt tanh abs max(a,b) min(a,b); potencia con ^; el tiempo se llama t
- opcional: tolerancia 1e-6 ; tolerancia_absoluta 1e-12 (si alguna variable tiende a cero)
- comentarios con #
- solo ecuaciones de primer orden: una ecuacion de segundo orden x'' se escribe con dos variables (x y su velocidad v)
- cuida las unidades y que las raices o logaritmos no reciban numeros negativos (usa max(0, ...) si hace falta)

Ejemplo 1 (pendulo amortiguado):
problema pendulo
variables  th = 1, w = 0
parametro  b entre 0.05 y 0.5
parametro  g = 9.81
parametro  L = 1
tiempo     de 0 a 20
d th = w
d w = -(g/L)*sin(th) - b*w

Ejemplo 2 (reaccion quimica rigida):
problema robertson
variables  y1 = 1, y2 = 0, y3 = 0
parametro  k1 entre 0.02 y 0.08
tiempo     de 0 a 40
d y1 = -k1*y1 + 1e4*y2*y3
d y2 =  k1*y1 - 1e4*y2*y3 - 3e7*y2^2
d y3 =  3e7*y2^2
tolerancia_absoluta 1e-12
"""

def log(m, archivo='px_ia_registro.txt'):
    print(m, flush=True)
    with open(os.path.join(AQUI, archivo), 'a', encoding='utf-8') as f: f.write(m + '\n')

# ------------------------------------------------------------------ la IA (Ollama local)
def api(ruta, datos=None, timeout=600):
    req = urllib.request.Request(URL + ruta, data=json.dumps(datos).encode() if datos is not None else None,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read().decode())

def elegir_modelo(pedido):
    try: nombres = [m['name'] for m in api('/api/tags', timeout=10).get('models', [])]
    except Exception:
        raise SystemExit('No encuentro Ollama en este PC. Abre la aplicacion Ollama y vuelve a intentarlo.')
    if pedido:
        if pedido not in nombres: raise SystemExit(f'El modelo {pedido} no esta en Ollama. Tienes: {", ".join(nombres)}')
        return pedido
    for p in PREFERIDOS:
        if p in nombres: return p
    otros = [n for n in nombres if 'embed' not in n]
    if not otros: raise SystemExit('Ollama no tiene ningun modelo de texto instalado.')
    return otros[0]

def pide_a_la_ia(modelo, mensajes):
    """Devuelve el texto de la IA. PXIA_RESPUESTAS=archivo (respuestas separadas por =====) sirve para probar sin Ollama."""
    fic = os.environ.get('PXIA_RESPUESTAS')
    if fic:
        resp = open(fic, encoding='utf-8').read().split('=====')
        k = sum(1 for m in mensajes if m['role'] == 'assistant')
        return resp[min(k, len(resp)-1)]
    r = api('/api/chat', {'model': modelo, 'messages': mensajes, 'stream': False,
                          'options': {'temperature': 0.2, 'num_ctx': 8192, 'seed': 1}})
    return r['message']['content']

def limpia(texto):
    texto = re.sub(r'<think>.*?</think>', '', texto, flags=re.S)          # modelos que "piensan" en voz alta
    texto = texto.replace('```pxl', '```').replace('```text', '```')
    if '```' in texto:
        partes = texto.split('```'); texto = max(partes[1::2] or [texto], key=len)
    lineas = texto.strip().splitlines()
    for i, l in enumerate(lineas):                                          # empieza donde empieza el problema
        if l.strip().lower().startswith('problema'): return '\n'.join(lineas[i:]).strip() + '\n'
    return texto.strip() + '\n'

# ------------------------------------------------------------------ el verificador (determinista: no depende de la IA)
def revisa_texto(texto):
    """PXL lo entiende? -> (pb, None) o (None, motivo legible para devolverselo a la IA)"""
    try:
        d = pxl.leer(texto, 'propuesta_ia'); pb = pxl.traducir(d)
    except ErrorPXL as e: return None, None, f'PXL marco un error: {e}'
    except Exception as e: return None, None, f'PXL no pudo leerlo: {type(e).__name__}: {e}'
    return d, pb, None

def revisa_numeros(pb, n=4):
    """Valores iniciales y derivadas finitos, y una corrida rapida con SciPy (independiente de la PX) sin explotar."""
    from scipy.integrate import solve_ivp
    Y0 = pb['y0'](n); P = pb['params'](n)
    for y, p in zip(Y0, P):
        f0 = np.array(pb['RHS_PY'](pb['T0'], y, p), dtype=float)
        if not np.all(np.isfinite(f0)): return f'la derivada no es un numero al empezar (valores {y}, parametros {p})'
        try:
            s = solve_ivp(lambda t, z: pb['RHS_PY'](t, z, p), (pb['T0'], pb['T1']), y, method='Radau', rtol=1e-6, atol=1e-9)
        except Exception as e: return f'SciPy no pudo resolverlo: {e}'
        if not s.success: return f'SciPy no termino: {s.message}'
        if not np.all(np.isfinite(s.y)) or np.abs(s.y).max() > 1e12: return 'la solucion explota (valores enormes o infinitos): revisa signos y unidades'
    return None

def propone(descripcion, modelo, intentos=4):
    mensajes = [{'role': 'system', 'content': GUIA}, {'role': 'user', 'content': 'Problema: ' + descripcion.strip()}]
    for k in range(1, intentos+1):
        texto = limpia(pide_a_la_ia(modelo, mensajes)); mensajes.append({'role': 'assistant', 'content': texto})
        d, pb, motivo = revisa_texto(texto)
        if pb is not None: motivo = revisa_numeros(pb)
        log(f'  intento {k}: ' + ('PXL y numeros correctos' if motivo is None else motivo))
        if motivo is None: return texto, d, pb, k
        mensajes.append({'role': 'user', 'content': f'Corrige el archivo PXL. Motivo: {motivo}. Responde solo con el archivo PXL completo.'})
    return None, None, None, intentos

# ------------------------------------------------------------------ explicacion (v2, 21 oct): la IA explica como Claude, sin inventar
ESTILO = """Eres el asistente de la PX y le explicas a Josh (constructor en Quebec, inventor de la PX) lo que acaba de pasar.
Escribe en espanol sencillo, honesto y directo, como un buen profesor que habla con un amigo. Reglas:
- Usa SOLO los datos que vienen en DATOS. No inventes numeros, resultados ni fuentes. Si algo no esta en DATOS, di "eso no lo se".
- Explica cada ecuacion termino por termino: que representa cada pedazo en la vida real (con un ejemplo cotidiano).
- Di que hizo la PX y que significan los numeros (cuantos sistemas, tiempo, error frente a SciPy, si cumple).
- Di con claridad lo que NO se puede concluir (por ejemplo: que las ecuaciones sean la fisica correcta; eso lo decide una persona).
- Termina con UN siguiente paso concreto.
- Formato: titulos cortos y listas solo cuando ayuden. Sin palabras de relleno ni exageraciones."""

def numeros_inventados(texto, datos):
    """devuelve los numeros de la explicacion que NO aparecen en los datos (control de honestidad, determinista)"""
    def nums(t): return set(re.findall(r'\d+(?:[.,]\d+)?(?:e-?\d+)?', t.replace(' ', '')))
    norm = lambda x: x.replace(',', '.').lstrip('0') or '0'
    en_datos = {norm(n) for n in nums(datos)}
    return sorted({n for n in nums(texto) if norm(n) not in en_datos and len(n) > 1 and not re.fullmatch(r'[1-9]', n)})

def explica(modelo, datos, pregunta=None, historia=None):
    m = historia or [{'role': 'system', 'content': ESTILO}, {'role': 'user', 'content': 'DATOS:\n' + datos + '\n\nExplicame al detalle que paso.'}]
    if pregunta: m.append({'role': 'user', 'content': pregunta + '\n(Responde solo con lo que esta en DATOS; si no esta, dilo.)'})
    if os.environ.get('PXIA_RESPUESTAS'): texto = 'Explicacion de prueba (sin Ollama).'
    else: texto = re.sub(r'<think>.*?</think>', '', api('/api/chat', {'model': modelo, 'messages': m, 'stream': False,
                         'options': {'temperature': 0.3, 'num_ctx': 8192, 'seed': 1}})['message']['content'], flags=re.S).strip()
    m.append({'role': 'assistant', 'content': texto})
    raros = numeros_inventados(texto, datos)
    if raros: texto += '\n\n[Aviso del verificador: estos numeros no estan en los datos de la PX, revisalos: ' + ', '.join(raros) + ']'
    return texto, m

# ------------------------------------------------------------------ programa
def main():
    ap = argparse.ArgumentParser(description='PX-IA: de palabras a motor PX verificado')
    ap.add_argument('descripcion', nargs='?'); ap.add_argument('--archivo')
    ap.add_argument('--tol', type=float, default=None); ap.add_argument('--sistemas', type=int, default=None)
    ap.add_argument('--modelo'); ap.add_argument('--sin_preguntar', action='store_true', help='no pide APROBAR (deja todo en propuestas/)')
    ap.add_argument('--sin_explicar', action='store_true', help='no pide la explicacion a la IA')
    a = ap.parse_args()
    desc = open(a.archivo, encoding='utf-8').read() if a.archivo else a.descripcion
    if not desc: print(__doc__); return
    os.chdir(AQUI); os.makedirs('propuestas', exist_ok=True)
    modelo = 'respuestas-de-prueba' if os.environ.get('PXIA_RESPUESTAS') else elegir_modelo(a.modelo)
    log(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} | modelo {modelo}\nDescripcion: {desc.strip()}')
    texto, d, pb, k = propone(desc, modelo)
    if pb is None: log('RESULTADO: la IA no logro un problema valido. No se guarda nada.'); return
    nombre = re.sub(r'[^a-z0-9_]', '', pb['NOMBRE'].lower()) or 'problema'
    open(f'propuestas/{nombre}.pxl', 'w', encoding='utf-8').write(f'# escrito por la IA ({modelo}) a partir de: {desc.strip()}\n' + texto)
    log('Ecuaciones propuestas (LEELAS: la PX comprueba los numeros, no si la fisica es la correcta):\n' + texto)

    # motor: el mismo codigo C99 que corre la PX (ecuaciones + derivada exacta + motores DOP853/Radau)
    open(f'propuestas/motor_{nombre}.c', 'w', encoding='utf-8').write(
        f'/* Motor PX para "{nombre}", generado por PXL a partir de las ecuaciones de la IA. C99, sin memoria dinamica.\n'
        f'   Funcion de entrada: resolver(...) ; ver px_general.py para el significado de cada argumento. */\n' + G.fuente(pb, 'double', cuda=False))
    log(f'Motor C99 guardado: propuestas/motor_{nombre}.c')

    # resolver con la PX y comparar con SciPy (independiente)
    try: be = G.GPU(); dev = be.cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception: be = G.CPUC(); dev = 'procesador (C99)'
    S = a.sistemas or (2000 if be.nombre == 'GPU' else 256); tol = a.tol or pb['TOL'] or 1e-6
    Y0 = pb['y0'](S); P = pb['params'](S); cuenta = [0]; reg = []
    t0 = time.perf_counter(); Y, st, dic = G.px(be, pb, Y0, P, tol, reg, 'ia_' + nombre, cuenta); seg = time.perf_counter() - t0
    idx = np.linspace(0, S-1, min(16, S)).astype(int); R = G.referencia(pb, Y0[idx], P[idx])
    piso = (pb['ATOL']/tol) if pb.get('ATOL') else 1e-6
    e = G.error(Y[idx], R, G.escala(R, piso)) / tol
    log(f'PX en {dev}: {S} sistemas, tol {tol:g}, {seg:.2f} s, {cuenta[0]/S:.0f} evaluaciones por sistema, Reviewer {dic}')
    log(f'Comparacion con SciPy Radau 1e-12 en {len(idx)} sistemas: peor error = {e:.2f} de lo pedido -> ' + ('CUMPLE' if e <= 1 else 'NO CUMPLE'))
    np.savetxt(f'propuestas/{nombre}_resultado.csv', np.c_[P[:, :max(1, len(d['params']))], Y], delimiter=',', fmt='%.17g',
               header=','.join(([p[0] for p in d['params']] or ['_']) + d['vars']), comments='')

    datos = (f'Descripcion de Josh: {desc.strip()}\nModelo de IA: {modelo}\nIntentos hasta un PXL valido: {k}\n'
             f'Ecuaciones (PXL):\n{texto}\nDispositivo: {dev}\nSistemas resueltos a la vez: {S}\nTolerancia pedida: {tol:g}\n'
             f'Tiempo: {seg:.2f} s\nEvaluaciones por sistema: {cuenta[0]/S:.0f}\nDictamen del Reviewer de la PX: {dic}\n'
             f'Peor error frente a SciPy (Radau 1e-12, {len(idx)} sistemas), en veces lo pedido: {e:.2f} ({"CUMPLE" if e <= 1 else "NO CUMPLE"})\n'
             f'Resultado final (promedio de cada variable): ' + ', '.join(f'{v} = {Y[:, j].mean():.6g}' for j, v in enumerate(d['vars'])))
    if not a.sin_explicar:
        exp, hist = explica(modelo, datos)
        log('\n===== EXPLICACION =====\n' + exp)
        open(f'propuestas/{nombre}_explicacion.md', 'w', encoding='utf-8').write(exp)
        if sys.stdin.isatty() and not a.sin_preguntar:
            while True:
                q = input('\nPreguntame algo sobre este resultado (Enter para seguir): ').strip()
                if not q: break
                r_, hist = explica(modelo, datos, q, hist); log(f'\nP: {q}\nR: {r_}')
    if e > 1 or dic != 'DENTRO':
        log('No se ofrece para la biblioteca: no cumplio la precision. Queda en propuestas/ para revisarlo.'); return
    if a.sin_preguntar or not sys.stdin.isatty():
        log('Queda en propuestas/. Para pasarlo a la biblioteca vuelve a correrlo sin --sin_preguntar y escribe APROBAR.'); return
    r = input('\nLeiste las ecuaciones y son las correctas? Escribe APROBAR para guardarlas en ejemplos/ (cualquier otra cosa: no): ')
    if r.strip() == 'APROBAR':
        destino = f'ejemplos/{nombre}.pxl'
        if os.path.exists(destino): destino = f'ejemplos/{nombre}_{time.strftime("%Y%m%d_%H%M")}.pxl'
        open(destino, 'w', encoding='utf-8').write(open(f'propuestas/{nombre}.pxl', encoding='utf-8').read())
        log(f'APROBADO por la persona: guardado en {destino}')
    else: log('No aprobado: queda solo en propuestas/.')

if __name__ == '__main__': main()
