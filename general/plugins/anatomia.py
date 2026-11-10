"""Plugin Anatomy: figuras isometricas interactivas (SVG) que explican una idea como una maquina real.
Paquete original sin modificar en terceros/anatomy/ (MIT, Ryan / wheresryan22, commit 1482e84).
Todo local: este plugin nunca publica en la galeria de internet (scripts/publish.mjs no se usa)."""
import os, shutil, subprocess

NOMBRE = 'anatomia'
DESCRIPCION = ('Figuras isometricas interactivas de Anatomy: lista los ejemplos, da la pagina HTML '
               'ya hecha (oscura o clara) y, si hay Node.js, la vuelve a construir. Sin internet.')

AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAQUETE = os.path.join(AQUI, 'terceros', 'anatomy')
EJEMPLOS = os.path.join(PAQUETE, 'examples')
TRABAJO = os.path.join(AQUI, 'anatomia_trabajo')  # copia donde se construye; el original no se toca

QUE_ES = {
    'dial-indicator': 'reloj comparador en su soporte (el mas pequeño)',
    'desk-computer': 'computadora de escritorio con teclado que escribe en la pantalla',
    'arcade-cabinet': 'maquina de arcade abierta: la moneda baja por la rampa y activa el interruptor',
    'raptor-engine': 'motor cohete en banco de pruebas, se desarma en 11 partes, con llama WebGL',
    'ripple-tank': 'cubeta de ondas sobre papel, luz y agua en WebGL',
    'push-button': 'boton pulsador',
    'turning-dial': 'dial de combinacion en 3D real con una mano robot',
    'test-rig': 'banco de prueba con resortes (React, sin pagina ya hecha)',
    'spot-plate': 'placa de gotas de vidrio (React, sin pagina ya hecha)',
}


def _carpeta(nombre):
    if not nombre or nombre not in os.listdir(EJEMPLOS):
        raise ValueError(f'No existe el ejemplo "{nombre}". Usa la accion "lista" para ver los que hay.')
    return os.path.join(EJEMPLOS, nombre)


def _html(nombre, claro):
    c = _carpeta(nombre)
    ruta = os.path.join(c, f'{nombre}{"-light" if claro else ""}.html')
    return ruta if os.path.isfile(ruta) else None


def ejecutar(entrada: dict) -> dict:
    if not os.path.isdir(EJEMPLOS):
        raise ValueError(f'Falta el paquete Anatomy en {PAQUETE}.')
    accion = entrada.get('accion', 'lista')
    claro = bool(entrada.get('claro', False))

    if accion == 'lista':
        filas = []
        for n in sorted(os.listdir(EJEMPLOS)):
            if os.path.isdir(os.path.join(EJEMPLOS, n)):
                filas.append({'ejemplo': n, 'que_es': QUE_ES.get(n, ''),
                              'pagina': _html(n, False),
                              'pdf_a4': sorted(f for f in os.listdir(os.path.join(EJEMPLOS, n)) if f.endswith('.pdf'))})
        return {'ejemplos': filas, 'instrucciones': os.path.join(PAQUETE, 'SKILL.md')}

    if accion == 'ver':
        nombre = entrada.get('ejemplo')
        ruta = _html(nombre, claro)
        if not ruta:
            raise ValueError(f'"{nombre}" no trae pagina ya hecha (es de React). Mira su codigo en {_carpeta(nombre)}.')
        return {'html': ruta}

    if accion == 'construir':
        nombre = entrada.get('ejemplo')
        _carpeta(nombre)
        if not os.path.isdir(TRABAJO):
            shutil.copytree(PAQUETE, TRABAJO)
        c = os.path.join(TRABAJO, 'examples', nombre)
        script = os.path.join(c, 'build.mjs')
        if not os.path.isfile(script):
            raise ValueError(f'"{nombre}" no tiene build.mjs (es de React).')
        node = shutil.which('node')
        if not node:
            raise ValueError('No encuentro Node.js. Instala Node 20.10 o mas nuevo desde nodejs.org; '
                             'mientras tanto usa la accion "ver", que abre la pagina ya hecha.')
        args = [node, script] + (['--light'] if claro else []) + (['--audit'] if entrada.get('auditar') else [])
        p = subprocess.run(args, cwd=c, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise ValueError(f'build.mjs de "{nombre}" fallo (codigo {p.returncode}): {(p.stderr or p.stdout)[-800:]}')
        ruta = os.path.join(c, f'{nombre}{"-light" if claro else ""}.html')
        return {'html': ruta if os.path.isfile(ruta) else None, 'texto': p.stdout.strip()[-800:]}

    raise ValueError(f'Accion desconocida "{accion}". Usa: lista, ver, construir.')
