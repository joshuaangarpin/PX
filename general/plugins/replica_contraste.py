"""Plugin de la PX: revisa que los textos se lean bien sobre su fondo (contraste WCAG); un par de colores o un archivo de colores.
Usa sin cambios la herramienta replica-design/contrast.py del paquete Replica (Jake Schincariol, licencia MIT), guardado en
terceros\\replica-skill. Devuelve {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos, 'texto': informe}."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _replica_comun import correr, lista

NOMBRE = 'replica_contraste'
DESCRIPCION = 'revisa que los textos se lean bien sobre su fondo (contraste WCAG); un par de colores o un archivo de colores'


def ejecutar(entrada):
    if entrada.get('texto') and entrada.get('fondo'):
        args = [entrada['texto'], entrada['fondo']]
    elif entrada.get('tokens'):
        args = [entrada['tokens']]
    else:
        args = entrada.get('args') or []
    if not args:
        raise ValueError('da "texto" y "fondo" (dos colores #rrggbb) o "tokens" (archivo json de colores)')
    return correr('replica-design', 'contrast', args)
