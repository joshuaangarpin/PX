"""Plugin de la PX: revisa una ficha para App Store y Google Play: largos, nombres ajenos y errores que causan rechazo.
Usa sin cambios la herramienta replica-launch/listing.py del paquete Replica (Jake Schincariol, licencia MIT), guardado en
terceros\\replica-skill. Devuelve {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos, 'texto': informe}."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _replica_comun import correr, lista

NOMBRE = 'replica_ficha_tienda'
DESCRIPCION = 'revisa una ficha para App Store y Google Play: largos, nombres ajenos y errores que causan rechazo'


def ejecutar(entrada):
    if not entrada.get('args') and not entrada.get('ficha'):
        raise ValueError('da "ficha": el archivo json de la ficha (ejemplo en terceros\\replica-skill\\replica-launch\\listing.example.json)')
    args = entrada.get('args') or [entrada['ficha']]
    if entrada.get('evitar'): args += ['--avoid', lista(entrada['evitar'])]
    return correr('replica-launch', 'listing', args)
