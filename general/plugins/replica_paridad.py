"""Plugin de la PX: mide cuanto de una lista de funciones ya esta hecho y que falta, en orden (matriz CSV de funciones).
Usa sin cambios la herramienta replica-diff/parity.py del paquete Replica (Jake Schincariol, licencia MIT), guardado en
terceros\\replica-skill. Devuelve {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos, 'texto': informe}."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _replica_comun import correr, lista

NOMBRE = 'replica_paridad'
DESCRIPCION = 'mide cuanto de una lista de funciones ya esta hecho y que falta, en orden (matriz CSV de funciones)'


def ejecutar(entrada):
    if not entrada.get('args') and not entrada.get('matriz'):
        raise ValueError('da "matriz": el CSV de funciones (plantilla en terceros\\replica-skill\\replica-recon\\features.csv)')
    args = entrada.get('args') or [entrada['matriz']]
    return correr('replica-diff', 'parity', args)
