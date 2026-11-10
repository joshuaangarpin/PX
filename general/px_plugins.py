"""PLUGINS DE LA PX: el corazon de la PX no se toca; cada plugin es un archivo aparte en la carpeta plugins/.

Contrato de un plugin (archivo plugins/<nombre>.py):
  NOMBRE = 'dibujo'                       nombre corto
  DESCRIPCION = 'que hace, en una linea'
  def ejecutar(entrada: dict) -> dict     recibe un diccionario y devuelve otro (nunca cambia archivos de la PX)
La PX calcula; el plugin hace lo suyo con los numeros (dibujar, verificar unidades, etc.).

Uso desde otro programa:
  import px_plugins
  px_plugins.lista()                       -> {nombre: descripcion}
  px_plugins.usar('dibujo', {'pxl': 'ejemplos/caida_aire.pxl'})
"""
import importlib.util, os, glob

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(AQUI, 'plugins')
_CARGADOS = {}


def cargar():
    for f in sorted(glob.glob(os.path.join(CARPETA, '*.py'))):
        clave = os.path.splitext(os.path.basename(f))[0]
        if clave.startswith('_') or clave in _CARGADOS:
            continue
        spec = importlib.util.spec_from_file_location(f'plugin_px_{clave}', f)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        if not hasattr(mod, 'ejecutar'):
            raise ValueError(f'el plugin {f} no tiene la funcion ejecutar(entrada)')
        _CARGADOS[getattr(mod, 'NOMBRE', clave)] = mod
    return _CARGADOS


def lista():
    return {n: getattr(m, 'DESCRIPCION', '') for n, m in cargar().items()}


def usar(nombre, entrada):
    p = cargar()
    if nombre not in p:
        raise KeyError(f'no hay un plugin llamado "{nombre}". Hay: {", ".join(p) or "ninguno"}')
    return p[nombre].ejecutar(entrada)
