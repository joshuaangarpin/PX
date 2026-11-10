# -*- coding: utf-8 -*-
"""Revisor local con Ollama para el bucle PX-IA de noche (v2).

Cada 10 minutos lee los resultados, le pide a Ollama una revision corta y la
agrega a REVISION_OLLAMA.md. Cada hora (cada 6 vueltas) Ollama escribe
NECESITO.txt: la lista de informacion que le falta. Claude la busca en
internet y deja las respuestas en INFO_INTERNET.txt y sus ordenes en
ORDENES_CLAUDE.txt; Ollama las lee en cada vuelta.

Ollama corre en el procesador (num_gpu 0) para no ensuciar las mediciones
de la tarjeta. No cambia ningun archivo del bucle: solo escribe
REVISION_OLLAMA.md, NECESITO.txt y PROPUESTAS_OLLAMA.txt.
"""
import json, os, re, sys, time, urllib.request, datetime

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, 'resultados')
MODELO = os.environ.get('MODELO', 'qwen2.5:1.5b')
MINUTOS = float(os.environ.get('MINUTOS', '10'))
CADA_HORA = max(1, round(60 / MINUTOS))
URL = 'http://127.0.0.1:11434/api/generate'

PROMPT = """Eres el revisor local del bucle PX-IA de Josh. Escribes en espanol sencillo.
OBJETIVO: que una palabra de la IA (qwen2.5:1.5b en 4 bits, RTX 4050 Laptop) salga
mas rapido que Ollama: 7,6 ms por palabra. La tarjeta lee como maximo ~192 GB/s;
cualquier numero mayor es trampa de cache y no cuenta. Regla de Josh: siempre ganar
precision; una pieza incorrecta nunca cuenta como mejora.

ORDENES DE CLAUDE (obedecelas primero):
{ordenes}

INFORMACION DE INTERNET QUE PEDISTE:
{info}

ESTADO ACTUAL DEL BUCLE:
{estado}

ULTIMAS RONDAS:
{indice}

ERRORES:
{errores}

ESTADO DEL BUCLE HACE 10 MINUTOS (datos reales, para ver que cambio):
{anterior}

Responde SOLO con estas secciones, maximo 25 lineas en total:
CAMBIO: que cambio entre el estado de hace 10 minutos y el actual (numeros exactos copiados de ahi; si nada cambio, escribe CAMBIO: ninguno).
ALERTAS: incorrectas, errores, variacion mayor a 5 %, o GB/s mayores a 192.
PROPUESTA: un solo ajuste concreto para probar (pieza, eje y valores), y por que.
{extra}
Si no sabes algo, escribe NO SE. No inventes cifras."""

EXTRA_HORA = """NECESITO: lista de 1 a 5 preguntas concretas que Claude debe buscar en internet
para que tu puedas proponer mejores ajustes (una por linea, empezando con "- ")."""


def leer(ruta, cola=None, maximo=3000):
    try:
        with open(ruta, encoding='utf-8', errors='replace') as f:
            t = f.read()
    except FileNotFoundError:
        return '(no existe)'
    if cola:
        t = '\n'.join(t.splitlines()[-cola:])
    return t[-maximo:] if len(t) > maximo else (t.strip() or '(vacio)')


def ultima_revision():
    t = leer(os.path.join(AQUI, 'REVISION_OLLAMA.md'), maximo=100000)
    partes = t.split('\n## ')
    return partes[-1][-1500:] if len(partes) > 1 else '(ninguna)'


def preguntar(texto):
    datos = json.dumps({'model': MODELO, 'prompt': texto, 'stream': False,
                        'keep_alive': '1m',
                        'options': {'num_gpu': 0, 'temperature': 0.2, 'num_ctx': 8192}}).encode()
    req = urllib.request.Request(URL, data=datos, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as r:
        txt = json.loads(r.read())['response']
    return re.sub(r'<think>.*?</think>', '', txt, flags=re.S).strip()   # por si el modelo piensa en voz alta


def seccion(resp, desde, hasta):
    """Texto de una seccion (sin importar mayusculas, tildes ni asteriscos)."""
    m = re.search(rf'^[\s*#]*{desde}[\s*]*:?', resp, re.I | re.M)
    if not m:
        return ''
    resto = resp[m.end():]
    if hasta:
        f = re.search(rf'^[\s*#]*{hasta}', resto, re.I | re.M)
        if f:
            resto = resto[:f.start()]
    return resto.strip(' :*\n')


def escribir(nombre, texto, agregar=True):
    with open(os.path.join(AQUI, nombre), 'a' if agregar else 'w', encoding='utf-8') as f:
        f.write(texto)


def una_vuelta(n):
    hora = (n % CADA_HORA == 0)
    texto = PROMPT.format(
        ordenes=leer(os.path.join(AQUI, 'ORDENES_CLAUDE.txt'), maximo=2000),
        info=leer(os.path.join(AQUI, 'INFO_INTERNET.txt'), maximo=2500),
        estado=leer(os.path.join(RES, 'ESTADO_ACTUAL.txt'), maximo=3000),
        indice=leer(os.path.join(RES, 'INDICE.txt'), cola=15),
        errores=leer(os.path.join(RES, 'ERRORES.txt'), cola=10, maximo=1000),
        anterior=leer(os.path.join(AQUI, 'estado_anterior_revisor.txt'), maximo=3000),
        extra=EXTRA_HORA if hora else '')
    t0 = time.time()
    resp = preguntar(texto)
    escribir('estado_anterior_revisor.txt', leer(os.path.join(RES, 'ESTADO_ACTUAL.txt'), maximo=3000), agregar=False)
    ahora = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    escribir('REVISION_OLLAMA.md', f'\n## {ahora}  (vuelta {n}, {MODELO}, {time.time()-t0:.0f} s)\n{resp}\n')
    prop = seccion(resp, 'PROPUESTA', 'NECESITO')
    if prop:
        escribir('PROPUESTAS_OLLAMA.txt', f'{ahora}  {" ".join(prop.split())}\n')
    lista = seccion(resp, 'NECESITO', None) if hora else ''
    if lista:
        vistas, unicas = set(), []
        for l in lista.splitlines():
            clave = re.sub(r'[^a-z0-9]', '', l.lower().replace('mejorar', 'optimizar'))
            if clave and clave not in vistas:
                vistas.add(clave); unicas.append(l.strip())
        escribir('NECESITO.txt', f'# Pedido de Ollama {ahora} (Claude lo busca en internet)\n' + '\n'.join(unicas) + '\n', agregar=False)
    print(f'[{ahora}] vuelta {n} lista ({time.time()-t0:.0f} s){"  + NECESITO" if hora else ""}')


def main():
    print(f'Revisor Ollama: modelo {MODELO}, cada {MINUTOS:g} min, en el procesador. Para salir: cierra la ventana.')
    n = 0
    while True:
        if os.path.exists(os.path.join(AQUI, 'PARAR_REVISOR.txt')):
            print('PARAR_REVISOR.txt encontrado: me detengo.'); return
        try:
            una_vuelta(n)
        except Exception as e:
            print(f'Error en la vuelta {n}: {e}. Revisa que Ollama este abierto (ollama serve) y que exista el modelo {MODELO}.')
        n += 1
        time.sleep(MINUTOS * 60)


if __name__ == '__main__':
    main()
