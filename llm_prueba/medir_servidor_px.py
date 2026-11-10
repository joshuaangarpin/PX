"""MEDIR DONDE SE PIERDE EL 3 % DEL SERVIDOR PX (archivo nuevo; servidor_px.py no se toca).

En la misma corrida y alternando, para las mismas 3 preguntas en formato chat:
  A) Ollama /api/chat                         (su eval_duration / eval_count)
  B) PX tarjeta sola                          (grafo + leer la ficha; sin pasar fichas a texto)
  C) PX bucle del servidor sin HTTP           (servidor_px.generar, el mismo codigo que usa el servidor)
  D) costo de pasar fichas a texto            (tk.texto de la lista creciente, solo CPU, ms por palabra)
3 vueltas; se usa la mediana. Escribe registro_medir_servidor_px.txt.
Uso: MEDIR_SERVIDOR_PX.bat, con el bucle de noche y SERVIDOR_PX.bat cerrados (comparten la tarjeta).
"""
import json, os, sys, time, statistics, urllib.request
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import servidor_px as S
import generar_px2 as G2
import piezas_k
from tokenizador import Tokenizador

PREGUNTAS = ['¿Cuál es la capital de Francia?', 'Explica en una frase qué es una viga de acero.', 'Write a haiku about winter in Quebec.']
VUELTAS, N = 3, 64


def ollama(preg):
    d = {'model': 'qwen2.5:1.5b', 'messages': [{'role': 'user', 'content': preg}], 'stream': False,
         'options': {'temperature': 0, 'top_k': 1, 'seed': 0, 'num_predict': N}}
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/chat', json.dumps(d).encode(),
                                                      {'Content-Type': 'application/json'}), timeout=600)
    r = json.loads(r.read())
    return r['message']['content'], r['eval_duration'] / 1e6 / max(1, r['eval_count']), r['eval_count']


def tarjeta_sola(ids, n):
    gen = S.GEN; s = gen.pz.s
    with s:
        gen.est.set(np.array([ids[0], 0], np.int32), stream=s)
        for t in ids[1:]:
            gen.grafo.launch(s)
            gen.est[0:1].set(np.array([t], np.int32), stream=s)
        gen.grafo.launch(s)
        tok = int(gen.est[0:1].get(stream=s)[0])
        t1 = time.perf_counter(); k = 0
        while True:                       # mismos lanzamientos que servidor_px.generar
            if tok in S.FIN:
                break
            k += 1
            if k >= n:
                break
            gen.grafo.launch(s)
            tok = int(gen.est[0:1].get(stream=s)[0])
        return (time.perf_counter() - t1) * 1e3 / max(1, k), k


def bucle_servidor(texto):
    it, est = S.generar(texto, N)
    txt = ''.join(it)
    return txt, est['eval_duration'] / 1e6 / max(1, est['eval_count']), est['eval_count']


def costo_texto(ids_salida):
    t = time.perf_counter()
    for i in range(1, len(ids_salida) + 1):
        S.TK.texto(ids_salida[:i])
    return (time.perf_counter() - t) * 1e3 / max(1, len(ids_salida))


def main():
    g = piezas_k.gguf()
    S.TK = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
    S.GEN = G2.GeneradorPX32()
    lin = [f'DONDE SE PIERDE EL TIEMPO DEL SERVIDOR PX  ({time.strftime("%Y-%m-%d %H:%M")})',
           f'{VUELTAS} vueltas alternadas, mediana; hasta {N} palabras; temperatura 0', '']
    ollama('Hola'); bucle_servidor(S.plantilla([{'role': 'user', 'content': 'Hola'}]))
    datos = {p: {'A': [], 'B': [], 'C': [], 'D': []} for p in PREGUNTAS}
    textos = {}
    for v in range(VUELTAS):
        for p in PREGUNTAS:
            texto = S.plantilla([{'role': 'user', 'content': p}])
            ta, ma, na = ollama(p)
            tc, mc, nc = bucle_servidor(texto)
            mb, nb = tarjeta_sola(S.TK.codificar(texto), N)
            ids_out = S.TK.codificar(tc)
            md = costo_texto(ids_out)
            for k, x in zip('ABCD', (ma, mb, mc, md)):
                datos[p][k].append(x)
            textos[p] = (ta, tc, na, nc)
            print(f'vuelta {v+1} {p[:30]!r}: Ollama {ma:.2f}  tarjeta {mb:.2f}  servidor {mc:.2f}  texto {md:.3f} ms', flush=True)
    med = lambda k: statistics.mean(statistics.median(datos[p][k]) for p in PREGUNTAS)
    for p in PREGUNTAS:
        ta, tc, na, nc = textos[p]
        lin += [f'PREGUNTA: {p}  ({na} palabras Ollama, {nc} PX, texto {"IGUAL" if ta == tc else "DIFERENTE"})',
                '  ' + '  '.join(f'{n} {statistics.median(datos[p][k]):.2f}' for k, n in zip('ABCD', ('Ollama', 'tarjeta', 'servidor', 'texto'))), '']
    A, B, C, D = med('A'), med('B'), med('C'), med('D')
    lin += ['RESUMEN (ms por palabra, mediana de cada pregunta, promedio de las 3):',
            f'  A Ollama                    {A:.2f}',
            f'  B PX tarjeta sola           {B:.2f}   ({100*(B/A-1):+.1f} % contra Ollama)',
            f'  C PX bucle del servidor     {C:.2f}   ({100*(C/A-1):+.1f} % contra Ollama)',
            f'  C - B (lo que agrega el servidor fuera de la tarjeta)  {C-B:.3f} ms',
            f'  D pasar fichas a texto (CPU)  {D:.3f} ms por palabra']
    print('\n'.join(lin))
    open(os.path.join(AQUI, 'registro_medir_servidor_px.txt'), 'a', encoding='utf-8').write('\n'.join(lin) + '\n' + '=' * 70 + '\n')


if __name__ == '__main__':
    main()
