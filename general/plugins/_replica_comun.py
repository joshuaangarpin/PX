"""Ayuda comun para los plugins replica_*: carga una herramienta del paquete Replica (terceros/replica-skill, licencia
MIT, Jake Schincariol) SIN modificarla y la llama igual que en la linea de comandos, pidiendo su resultado en JSON.
El nombre empieza con _ para que px_plugins no lo cargue como plugin."""
import contextlib, importlib.util, io, json, os

AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAQUETE = os.path.join(AQUI, 'terceros', 'replica-skill')
_MODS = {}


def herramienta(carpeta, nombre):
    clave = (carpeta, nombre)
    if clave not in _MODS:
        ruta = os.path.join(PAQUETE, carpeta, nombre + '.py')
        if not os.path.isfile(ruta):
            raise FileNotFoundError(f'falta {ruta}: copia el paquete Replica en terceros\\replica-skill')
        spec = importlib.util.spec_from_file_location('replica_' + nombre, ruta)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _MODS[clave] = mod
    return _MODS[clave]


def correr(carpeta, nombre, args, pedir_json=True):
    """-> {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos (o texto), 'texto': lo que imprimio}; error claro si no pudo."""
    mod = herramienta(carpeta, nombre)
    args = [str(a) for a in args] + (['--json'] if pedir_json and '--json' not in args else [])
    salida, errores = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(salida), contextlib.redirect_stderr(errores):
        try:
            codigo = mod.main(args)
        except SystemExit as e:
            codigo = e.code if isinstance(e.code, int) else 1
    texto = salida.getvalue()
    try:
        resultado = json.loads(texto)
    except ValueError:
        resultado = texto
    if (codigo or 0) >= 2:      # 2 = la herramienta no pudo trabajar (archivo malo, columnas que faltan...)
        raise ValueError(f'{nombre}: ' + (errores.getvalue().strip() or texto.strip() or 'no pudo trabajar con esos datos'))
    return {'codigo': codigo or 0, 'resultado': resultado, 'texto': texto}


def lista(valor):
    if not valor:
        return ''
    return valor if isinstance(valor, str) else ','.join(valor)
