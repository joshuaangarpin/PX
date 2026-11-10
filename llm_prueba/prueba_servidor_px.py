"""Prueba del servidor PX: las mismas preguntas en formato chat a Ollama (11434) y a la PX (11435).
Si el texto sale igual, la entrada tipo Ollama y la plantilla de chat estan bien. Escribe registro_servidor_px.txt."""
import json, os, time, urllib.request
AQUI = os.path.dirname(os.path.abspath(__file__))
PREGUNTAS = ['¿Cuál es la capital de Francia?', 'Explica en una frase qué es una viga de acero.', 'Write a haiku about winter in Quebec.']
def chat(puerto, preg, stream=False):
    d = {'model': 'qwen2.5:1.5b', 'messages': [{'role': 'user', 'content': preg}], 'stream': stream,
         'options': {'temperature': 0, 'top_k': 1, 'seed': 0, 'num_predict': 64}}
    r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{puerto}/api/chat', json.dumps(d).encode(),
                                                      {'Content-Type': 'application/json'}), timeout=600)
    if not stream:
        return json.loads(r.read())
    partes, ult = [], None
    for linea in r:
        if linea.strip():
            ult = json.loads(linea); partes.append(ult['message']['content'])
    ult['message']['content'] = ''.join(partes); ult['trozos'] = len(partes)
    return ult
lin = [f'SERVIDOR PX (11435) vs OLLAMA (11434), formato chat  ({time.strftime("%Y-%m-%d %H:%M")})', '']
chat(11434, 'Hola')
ms_ol, ms_px, iguales = [], [], 0
for p in PREGUNTAS:
    a = chat(11434, p); b = chat(11435, p)
    ta, tb = a['message']['content'], b['message']['content']
    ma, mb = a['eval_duration'] / 1e6 / max(1, a['eval_count']), b['eval_duration'] / 1e6 / max(1, b['eval_count'])
    ms_ol.append(ma); ms_px.append(mb); iguales += ta == tb
    lin += [f'PREGUNTA: {p}', f'  Ollama {ma:5.2f} ms  {ta!r}', f'  PX     {mb:5.2f} ms  {tb!r}', f'  -> {"IGUAL" if ta == tb else "DIFERENTE"}', '']
s = chat(11435, PREGUNTAS[0], stream=True)
lin += [f'Prueba en trozos (stream) con la PX: {s["trozos"]} trozos, texto {s["message"]["content"]!r}, done_reason {s["done_reason"]}', '',
        f'RESUMEN: Ollama {sum(ms_ol)/3:.2f} ms por palabra, PX {sum(ms_px)/3:.2f} ms por palabra (cada uno con su cronometro), textos iguales {iguales} de 3']
print('\n'.join(lin))
open(os.path.join(AQUI, 'registro_servidor_px.txt'), 'a', encoding='utf-8').write('\n'.join(lin) + '\n' + '=' * 70 + '\n')
