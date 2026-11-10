"""Plugin de la PX: ordena quejas y pedidos de usuarios reales (CSV de resenas con enlace) por tema, con sus palabras exactas.
Usa sin cambios la herramienta replica-entrepreneur/reviews.py del paquete Replica (Jake Schincariol, licencia MIT), guardado en
terceros\\replica-skill. Devuelve {'codigo': 0 bien / 1 encontro problemas, 'resultado': datos, 'texto': informe}."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _replica_comun import correr, lista

NOMBRE = 'replica_resenas'
DESCRIPCION = 'ordena quejas y pedidos de usuarios reales (CSV de resenas con enlace) por tema, con sus palabras exactas'


def ejecutar(entrada):
    if not entrada.get('csv') and not entrada.get('args'):
        raise ValueError('da "csv": archivo con columnas source,url,date,rating,text (cada resena con su enlace)')
    args = entrada.get('args') or [entrada['csv']]
    if entrada.get('temas'): args += ['--themes', entrada['temas']]
    if entrada.get('meses'): args += ['--months', entrada['meses']]
    if entrada.get('hoy'): args += ['--today', entrada['hoy']]
    if entrada.get('salida'):      # el informe en markdown se escribe aparte (con --json la herramienta no lo escribe)
        correr('replica-entrepreneur', 'reviews', args + ['--out', entrada['salida']], pedir_json=False)
    return correr('replica-entrepreneur', 'reviews', args)
