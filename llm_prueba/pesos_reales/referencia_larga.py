"""Juez del caso LARGO (868 fichas): la cuenta exacta en el procesador (float32/64, referencia_qwen.py)
genera las primeras palabras; se compara con lo que dijeron la PX v2 y Ollama en registro_generar_px.txt."""
import os, sys, time, random
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.dirname(AQUI))
from gguf_mini import GGUF
from tokenizador import Tokenizador
from referencia_qwen import Qwen2, ruta_modelo
src = open(os.path.join(os.path.dirname(AQUI), 'generar_px3.py'), encoding='utf-8').read()
ns = {'random': random}; exec(src[src.index('TAREAS ='):src.index('def ollama_largo')], ns)
PX = 'Resumen de la bitacora:\n\n1. La obra se desarrolló en 22 días.\n2. El clima varió significativamente'
OL = 'Resumen de la bitacora:\n\n1. La obra se realizó en varias etapas, con diferentes tipos de trabajo'
g = GGUF(ruta_modelo()); tk = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
ids = tk.codificar(ns['prompt'](22)); print('fichas de la pregunta:', len(ids), flush=True)
t0 = time.time(); red = Qwen2(g); out, marg = red.generar(ids, 16); txt = tk.texto(out)
def comun(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n
lin = [f'JUEZ CASO LARGO ({time.strftime("%Y-%m-%d %H:%M")}, {time.time()-t0:.0f} s en el procesador)',
       f'  referencia exacta: {txt!r}',
       f'  letras iguales con la PX v2: {comun(txt, PX)}   con Ollama: {comun(txt, OL)}   (de {len(txt)})',
       f'  margen entre 1a y 2a opcion en cada palabra: {[round(m, 3) for m in marg]}']
print('\n'.join(lin)); open(os.path.join(AQUI, 'registro_pesos_reales.txt'), 'a', encoding='utf-8').write('\n'.join(lin) + '\n' + '=' * 70 + '\n')
