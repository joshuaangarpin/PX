"""Anatomy dentro de la PX: muestra los ejemplos y abre el que elijas en el navegador.
Uso: doble clic en ANATOMIA_PX.bat"""
import os, sys, webbrowser
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import px_plugins

if __name__ == '__main__':
    r = px_plugins.usar('anatomia', {'accion': 'lista'})
    con_pagina = [e for e in r['ejemplos'] if e['pagina']]
    for i, e in enumerate(con_pagina, 1):
        print(f"  {i}. {e['ejemplo']}: {e['que_es']}" + (f"  (PDF A4: {len(e['pdf_a4'])})" if e['pdf_a4'] else ''))
    elegido = input('Numero del ejemplo (Enter = 1): ').strip() or '1'
    claro = input('Tema claro? (s/N): ').strip().lower() == 's'
    e = con_pagina[int(elegido) - 1]
    v = px_plugins.usar('anatomia', {'accion': 'ver', 'ejemplo': e['ejemplo'], 'claro': claro})
    print('Abriendo', v['html'])
    webbrowser.open('file:///' + v['html'].replace('\\', '/'))
