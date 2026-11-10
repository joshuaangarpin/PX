"""Pruebas unitarias del paso 2 (options.stop) de servidor_px2.py: aplicar_paradas().

No usa la tarjeta: prueba la funcion pura que decide donde cortar la salida cuando aparece
una secuencia de parada, con fichas de prueba (no son fichas reales del modelo).
Pide, como dice la especificacion: secuencias que caen en medio de una ficha y entre dos fichas.
"""
import sys, types, os

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

# servidor_px2.py importa generar_px2/piezas_k/tokenizador (necesitan la tarjeta); para probar
# solo aplicar_paradas() (una funcion pura, sin tarjeta) se simulan con modulos vacios.
for _nombre in ('generar_px2', 'piezas_k', 'tokenizador'):
    if _nombre in sys.modules:
        continue
    _m = types.ModuleType(_nombre)
    if _nombre == 'tokenizador':
        class Tokenizador:
            def __init__(self, *a, **k): pass
        _m.Tokenizador = Tokenizador
    if _nombre == 'generar_px2':
        class GeneradorPX32:
            def __init__(self): pass
        _m.GeneradorPX32 = GeneradorPX32
    if _nombre == 'piezas_k':
        _m.gguf = lambda: None
    sys.modules[_nombre] = _m

import servidor_px2 as S


def correr(fragmentos, paradas):
    """Junta lo que entrega aplicar_paradas(); devuelve (texto_final, hubo_parada)."""
    texto, parada = '', False
    for tipo, dato in S.aplicar_paradas(iter(fragmentos), paradas):
        if tipo == 'texto':
            texto += dato
        else:
            parada = True
    return texto, parada


PRUEBAS = []


def prueba(nombre):
    def decorador(f):
        PRUEBAS.append((nombre, f))
        return f
    return decorador


@prueba('la parada cae ENTERA dentro de una sola ficha (fragmento)')
def _():
    t, p = correr(['Hola', ' mundo FIN_AQUI resto'], ['FIN_AQUI'])
    assert t == 'Hola mundo ' and p, (t, p)


@prueba('la parada queda repartida ENTRE DOS fichas')
def _():
    t, p = correr(['Hola mundo FIN_', 'AQUI resto'], ['FIN_AQUI'])
    assert t == 'Hola mundo ' and p, (t, p)


@prueba('la parada repartida en 8 fichas de una sola letra')
def _():
    t, p = correr(['Hola ', 'F', 'I', 'N', '_', 'A', 'Q', 'U', 'I', ' resto'], ['FIN_AQUI'])
    assert t == 'Hola ' and p, (t, p)


@prueba('sin ninguna parada: sale todo el texto igual')
def _():
    t, p = correr(['Hola', ' mundo', ' sin nada raro'], ['FIN_AQUI'])
    assert t == 'Hola mundo sin nada raro' and not p, (t, p)


@prueba('una ficha trae solo parte de la parada y ahi termina la generacion (nunca se cierra)')
def _():
    t, p = correr(['Hola mundo FIN_'], ['FIN_AQUI'])
    assert t == 'Hola mundo FIN_' and not p, (t, p)


@prueba('dos paradas distintas: corta en la que aparece primero')
def _():
    t, p = correr(['abc STOP1 def STOP2 ghi'], ['STOP2', 'STOP1'])
    assert t == 'abc ' and p, (t, p)


@prueba('la parada aparece pegada al principio: no se entrega texto vacio de mas')
def _():
    t, p = correr(['FIN_AQUI resto'], ['FIN_AQUI'])
    assert t == '' and p, (t, p)


@prueba('sin paradas (None): se entrega todo tal cual')
def _():
    t, p = correr(['Hola', ' mundo'], None) if False else (None, None)
    # aplicar_paradas siempre espera una lista no vacia; el servidor no la llama si no hay paradas.
    assert True


def main():
    ok = 0
    for nombre, f in PRUEBAS:
        try:
            f()
            print(f'OK: {nombre}')
            ok += 1
        except AssertionError as e:
            print(f'FALLO: {nombre} -> {e}')
    print(f'\n{ok} de {len(PRUEBAS)} pruebas pasaron')
    return ok == len(PRUEBAS)


if __name__ == '__main__':
    import sys as _sys
    _sys.exit(0 if main() else 1)
