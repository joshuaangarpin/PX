"""Mide la velocidad de Ollama (usa llama.cpp por dentro) con el mismo modelo, como referencia de una IA de lenguaje completa."""
import json, urllib.request
MODELO = 'qwen2.5:1.5b'
def pedir(prompt, n):
    d = json.dumps({'model': MODELO, 'prompt': prompt, 'stream': False, 'options': {'num_predict': n, 'temperature': 0}}).encode()
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/generate', d, {'Content-Type': 'application/json'}), timeout=600)
    return json.loads(r.read())
try:
    pedir('Hola', 8)  # calentamiento: carga el modelo en la tarjeta
    res = [pedir('Explica en espanol, paso a paso, como funciona un motor electrico.', 256) for _ in range(3)]
    for i, r in enumerate(res, 1):
        print(f'Corrida {i}: {r["eval_count"]} palabras en {r["eval_duration"]/1e9:.2f} s = {r["eval_count"]/(r["eval_duration"]/1e9):.1f} palabras/s')
    m = sum(r['eval_count']/(r['eval_duration']/1e9) for r in res)/len(res)
    print(f'Ollama ({MODELO}): media {m:.1f} palabras por segundo = {1000/m:.1f} ms por palabra (modelo completo, 28 bloques)')
except Exception as e:
    print('No pude hablar con Ollama:', e, '\n-> Abre la aplicacion Ollama y vuelve a correr este .bat.')
