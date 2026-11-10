"""Plugin de la PX: busca en una carpeta restos de una marca ajena (nombres, dominios, colores) antes de publicar.
Usa sin cambios la herramienta replica-brand/sweep.py del paquete Replica (Jake Schincariol, licencia MIT), guardado en
terceros\\replica-skill. Devuelve {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos, 'texto': informe}."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _replica_comun import correr, lista

NOMBRE = 'replica_marca'
DESCRIPCION = 'busca en una carpeta restos de una marca ajena (nombres, dominios, colores) antes de publicar'


def ejecutar(entrada):
    args = entrada.get('args') or [entrada.get('carpeta', '.')]
    if entrada.get('evitar'): args += ['--avoid', lista(entrada['evitar'])]
    if entrada.get('dominios'): args += ['--domains', lista(entrada['dominios'])]
    if entrada.get('colores'): args += ['--colors', lista(entrada['colores'])]
    if not entrada.get('args') and not (entrada.get('evitar') or entrada.get('dominios') or entrada.get('colores')):
        raise ValueError('da al menos "evitar" (nombres), "dominios" o "colores" a buscar')
    return correr('replica-brand', 'sweep', args)
