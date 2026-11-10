"""GENERAR CON LA PX, prueba 3: TEXTOS LARGOS (la memoria de la atencion pesa mas).

Se le da a la IA una bitacora de obra inventada (un renglon por dia, numeros distintos) y una pregunta sobre ella.
Tres tamanos: corto, medio y el mas largo que cabe en la memoria de la PX (1 024 fichas, contando la respuesta).
Para cada uno: Ollama y la PX v2 (atencion float32, generar_px2.py) en el mismo momento; textos y ms por palabra.
No cambia ningun archivo existente. Uso: GENERAR_PX3.bat (con el bucle de noche detenido).
"""
import os, sys, time, random
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import generar_px as G
import generar_px2 as G2
import piezas_k
from tokenizador import Tokenizador

N_RESP = 128
LMAX = 1024
OLL_CTX = 2048
TAREAS = ['colado de concreto', 'armado de acero', 'cimbra', 'excavacion', 'relleno compactado', 'muros de bloque']
CLIMA = ['soleado', 'nublado', 'lluvia ligera', 'lluvia fuerte', 'viento', 'nieve']


def bitacora(dias, semilla=7):
    rng = random.Random(semilla)
    filas = []
    for d in range(1, dias + 1):
        filas.append(f'Dia {d}: {rng.choice(TAREAS)}, {rng.randint(4, 30)} m3 de concreto, '
                     f'{rng.randint(3, 14)} trabajadores, clima {rng.choice(CLIMA)}, temperatura {rng.randint(-12, 24)} C.')
    return '\n'.join(filas)


def prompt(dias):
    txt = bitacora(dias)
    preg = ('Esta es la bitacora de una obra en Quebec:\n' + txt +
            '\n\nResume la bitacora en 3 puntos y di que dia hubo mas trabajadores.')
    return f'<|im_start|>user\n{preg}<|im_end|>\n<|im_start|>assistant\n'


def ollama_largo(p, n, descargar=False):
    import json, urllib.request
    d = {'model': G.MODELO, 'prompt': p, 'raw': True, 'stream': False,
         'options': {'temperature': 0, 'top_k': 1, 'seed': 0, 'num_predict': n, 'num_ctx': OLL_CTX}}
    if descargar:
        d['keep_alive'] = 0
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/generate', json.dumps(d).encode(),
                                                      {'Content-Type': 'application/json'}), timeout=900)
    return json.loads(r.read())


def main():
    g = piezas_k.gguf()
    tk = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
    # el mas largo que cabe: pregunta + respuesta <= 1 024
    dias_max = 1
    while len(tk.codificar(prompt(dias_max + 1))) + N_RESP <= LMAX:
        dias_max += 1
    casos = [('corto', 3), ('medio', max(4, dias_max // 2)), ('largo', dias_max)]
    prompts = [prompt(d) for _, d in casos]
    largos = [len(tk.codificar(p)) for p in prompts]

    lineas = [f'TEXTOS LARGOS: PX v2 (float32) vs OLLAMA  ({time.strftime("%Y-%m-%d %H:%M")})',
              f'hasta {N_RESP} palabras de respuesta, temperatura 0, pesos reales, mismo momento', '']
    ol = []
    if G.ruta_ollama_ok():
        ollama_largo('Hola', 4)
        for i, p in enumerate(prompts):
            r = ollama_largo(p, N_RESP, descargar=(i == len(prompts) - 1))
            ol.append((r['response'], 1000 * r['eval_duration'] / 1e9 / max(1, r['eval_count']), r['eval_count'],
                       r.get('prompt_eval_count')))
        time.sleep(3)
    else:
        lineas.append('Ollama no responde: solo se mide la PX.')
    ns = [o[2] for o in ol] if ol else [N_RESP] * len(prompts)
    nombre, res, ms_tarjeta = G2.correr(G2.GeneradorPX32, 'PX v2 (float32)', tk, prompts, ns)
    iguales = 0
    for i, (caso, dias) in enumerate(casos):
        txt, ms, pasos = res[i]
        lineas.append(f'CASO {caso.upper()}: {dias} dias de bitacora, pregunta de {largos[i]} fichas'
                      + (f' (Ollama conto {ol[i][3]})' if ol else ''))
        if ol:
            igual = txt == ol[i][0]
            iguales += igual
            pref = 0
            while pref < min(len(txt), len(ol[i][0])) and txt[pref] == ol[i][0][pref]:
                pref += 1
            lineas += [f'  Ollama: {ol[i][1]:5.2f} ms por palabra ({ol[i][2]} palabras)',
                       f'  PX v2:  {ms:5.2f} ms por palabra ({pasos + 1} palabras)  -> '
                       + ('texto IGUAL' if igual else f'texto DIFERENTE desde la letra {pref + 1} de {len(ol[i][0])}'),
                       f'  Ollama dijo: {ol[i][0][:300]!r}', f'  PX dijo:     {txt[:300]!r}']
        else:
            lineas.append(f'  PX v2: {ms:5.2f} ms por palabra: {txt[:300]!r}')
        lineas.append('')
    if ol:
        lineas += ['RESUMEN (ms por palabra):'] + [
            f'  {casos[i][0]:6s} ({largos[i]:4d} fichas): Ollama {ol[i][1]:5.2f}  PX v2 {res[i][1]:5.2f}  '
            f'-> PX {100 * (res[i][1] / ol[i][1] - 1):+.1f} %' for i in range(len(casos))] + \
            [f'  textos iguales a Ollama: {iguales} de {len(casos)}']
    with open(os.path.join(AQUI, 'registro_generar_px.txt'), 'a', encoding='utf-8') as f:
        f.write('\n'.join(lineas) + '\n' + '=' * 70 + '\n')
    print('\n'.join(lineas))


if __name__ == '__main__':
    main()
