"""Usa el plugin de dibujo de la PX con un archivo .pxl y abre la pagina resultante.
Uso: python dibujar_pxl.py ejemplos/caida_aire.pxl   (o arrastrar el .pxl sobre DIBUJAR_PXL.bat)"""
import os, sys, webbrowser
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import px_plugins

if __name__ == '__main__':
    archivo = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, 'ejemplos', 'caida_aire.pxl')
    print('Plugins disponibles:', px_plugins.lista())
    r = px_plugins.usar('dibujo', {'pxl': archivo})
    print(f"Listo: {r['sistemas']} sistemas, {r['cuadros']} cuadros, {r['segundos']:.1f} s. Dictamenes: {sorted(set(map(str, r['dictamenes'])))}")
    print('Pagina:', r['html'])
    webbrowser.open('file:///' + r['html'].replace('\\', '/'))
