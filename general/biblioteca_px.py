"""Biblioteca de la PX: importa lo que hay en biblioteca/entrada/, comprueba los libros guardados y abre el catalogo.
Uso: doble clic en BIBLIOTECA_PX.bat"""
import os, sys, webbrowser
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import px_plugins

if __name__ == '__main__':
    r = px_plugins.usar('biblioteca', {'accion': 'importar'})
    for t, estado in r['guardados']:
        print(f'  guardado: {t} ({estado})')
    for e in r['errores']:
        print('  PROBLEMA:', e)
    v = px_plugins.usar('biblioteca', {'accion': 'verificar'})
    print(f"Libros enteros comprobados: {v['bien']} bien" + (f", {len(v['problemas'])} con problemas:" if v['problemas'] else '.'))
    for p in v['problemas']:
        print('  ', p)
    c = px_plugins.usar('biblioteca', {'accion': 'catalogo_html'})
    print(f"Catalogo con {c['libros']} libros: {c['html']}")
    print('Para agregar mas: llena biblioteca\\entrada\\catalogo_entrada.csv (con Excel), pon los archivos en biblioteca\\entrada\\ y vuelve a hacer doble clic.')
    webbrowser.open('file:///' + c['html'].replace('\\', '/'))
