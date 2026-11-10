"""Plugin de la PX: compara dos capturas de pantalla PNG (disposicion o pixel a pixel) y dice donde difieren.
Usa sin cambios la herramienta replica-diff/imgdiff.py del paquete Replica (Jake Schincariol, licencia MIT), guardado en
terceros\\replica-skill. Devuelve {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos, 'texto': informe}."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _replica_comun import correr, lista

NOMBRE = 'replica_imagenes'
DESCRIPCION = 'compara dos capturas de pantalla PNG (disposicion o pixel a pixel) y dice donde difieren'


def ejecutar(entrada):
    if not entrada.get('args') and not (entrada.get('original') and entrada.get('nueva')):
        raise ValueError('da "original" y "nueva": dos capturas PNG')
    args = entrada.get('args') or [entrada['original'], entrada['nueva']]
    if entrada.get('modo'): args += ['--mode', entrada['modo']]
    if entrada.get('salida'): args += ['--out', entrada['salida']]
    return correr('replica-diff', 'imgdiff', args)
