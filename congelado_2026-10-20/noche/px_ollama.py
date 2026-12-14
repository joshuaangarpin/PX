"""PRUEBA: la PX y la memoria de la IA en tu tarjeta (Ollama).
Mide, con un modelo pequeno de tu Ollama, que pasa al guardar la 'memoria de conversacion' (cache KV) con menos precision:
  f16 (normal) | q8_0 (8 bits) | q4_0 (4 bits)       x      contexto de 2048 | 8192 | 16384 tokens
Por cada combinacion: memoria de video usada, velocidad (tokens/s leyendo y escribiendo), y CALIDAD:
  - aguja en el pajar: se esconde un codigo al principio, en medio y al final de un texto largo y se le pide que lo diga
  - parecido de la respuesta con la de f16 (misma pregunta, temperatura 0)
Es lo que la PX tendria que decidir sola: cuanta precision necesita cada contexto sin perder calidad.
Resultado: ollama_res.csv y ollama_registro3.txt. Deja Ollama como estaba al terminar (si estaba abierto, lo vuelve a abrir)."""
import os, sys, json, time, subprocess, urllib.request, random, difflib, csv, shutil

URL = 'http://127.0.0.1:11434'
def api(ruta, datos=None, timeout=900):
    req = urllib.request.Request(URL+ruta, data=json.dumps(datos).encode() if datos is not None else None,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read().decode())

def log(m):
    print(m, flush=True)
    with open('ollama_registro3.txt', 'a', encoding='utf-8') as f: f.write(m+'\n')

def vram_mb():
    try:
        s = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
        return float(s.strip().split('\n')[0])
    except Exception: return float('nan')

def matar_ollama():
    # v3 (20 oct): las versiones nuevas de Ollama cargan el modelo en 'llama-server.exe'. Antes no se cerraba ese proceso,
    # el modelo de la combinacion anterior se quedaba ocupando la tarjeta y la memoria, y las pruebas siguientes fallaban
    # por falta de memoria (o median la memoria de dos modelos a la vez). Ahora se cierran todos y se espera a que se liberen.
    for im in ('ollama app.exe', 'ollama.exe', 'ollama_llama_server.exe'):
        subprocess.run(['taskkill', '/IM', im, '/F', '/T'], capture_output=True)
    # solo los llama-server que son de Ollama (si tienes otro llama-server tuyo, no se toca)
    subprocess.run(['powershell', '-NoProfile', '-Command',
                    "Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\\Ollama\\*' } | Stop-Process -Force"],
                   capture_output=True)
    time.sleep(5)

def arrancar(kv):
    env = dict(os.environ, OLLAMA_FLASH_ATTENTION='1', OLLAMA_KV_CACHE_TYPE=kv, OLLAMA_NUM_PARALLEL='1', OLLAMA_MAX_LOADED_MODELS='1')
    p = subprocess.Popen(['ollama', 'serve'], env=env, stdout=subprocess.DEVNULL, stderr=open(f'ollama_serve_{kv}.log', 'w'),
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    for _ in range(60):
        try: api('/api/tags', timeout=5); return p
        except Exception: time.sleep(1)
    raise RuntimeError('ollama serve no arranco')

def pajar(n_palabras, codigo, pos, rnd):
    palabras = ('el rio cruza la montana mientras la ciudad duerme y los trenes llevan cartas viejas hacia el norte '
                'una maquina cuenta numeros sin parar y nadie recuerda por que empezo la cuenta').split()
    txt = [rnd.choice(palabras) for _ in range(n_palabras)]
    k = int(pos*len(txt)); txt.insert(k, f'. Dato importante: el codigo secreto es {codigo}. ')
    return ' '.join(txt)

def main():
    if not shutil.which('ollama'): log('No encuentro ollama en este PC.'); return
    estaba = subprocess.run(['tasklist'], capture_output=True, text=True).stdout.lower().count('ollama app.exe') > 0
    matar_ollama(); p = arrancar('f16')
    modelos = api('/api/tags').get('models', [])
    log('modelos: ' + ', '.join(f"{m['name']} ({m['size']/2**30:.1f} GB)" for m in modelos))
    nombres = [m['name'] for m in modelos]
    elegidos = [n for n in ('qwen3:4b-instruct', 'qwen2.5vl:3b') if n in nombres]
    if not elegidos:
        cand = sorted([m for m in modelos if m['size'] < 3.2*2**30 and 'embed' not in m['name']], key=lambda m: -m['size'])
        if not cand: log('No hay un modelo de menos de 3.2 GB para probar con 6 GB de tarjeta.'); p.kill(); return
        elegidos = [cand[0]['name']]
    log(f'modelos elegidos: {elegidos}')
    p.kill(); time.sleep(3)
    filas = []; base = {}
    for modelo, kv in [(m, k) for m in elegidos for k in ('f16', 'q8_0', 'q4_0')]:
        matar_ollama(); log(f'tarjeta usada antes de cargar {modelo} {kv}: {vram_mb():.0f} MB (todo el PC)'); p = arrancar(kv)
        for ctx in (2048, 8192, 16384, 32768):
            n_pal = int(ctx*0.55)                       # ~0.55 palabras por token para que el texto llene la mayor parte del contexto
            aciertos = 0; vel_l = []; vel_e = []; vram = []; parecido = []
            for pos in (0.1, 0.5, 0.9):
                rc = random.Random(int(ctx*100+pos*10)); codigo = f'{rc.randint(1000, 9999)}-{rc.choice("ABCDEFGHJK")}{rc.randint(10, 99)}'
                texto = pajar(n_pal, codigo, pos, random.Random(int(ctx*10+pos*100)))
                q = texto + '\n\nPregunta: cual es el codigo secreto que aparece en el texto? Responde solo el codigo.'
                try:
                    r = api('/api/generate', {'model': modelo, 'prompt': q, 'stream': False,
                                              'options': {'num_ctx': ctx, 'temperature': 0, 'seed': 1, 'num_predict': 24}})
                except Exception as ex:
                    log(f'{kv} ctx={ctx} pos={pos}: ERROR {ex}'); continue
                resp = r.get('response', ''); ok = codigo in resp; aciertos += ok
                try: vram.append(sum(m.get('size_vram', 0) for m in api('/api/ps', timeout=10).get('models', []))/2**20)
                except Exception: vram.append(vram_mb())
                if r.get('prompt_eval_duration'): vel_l.append(r['prompt_eval_count']/(r['prompt_eval_duration']/1e9))
                if r.get('eval_duration'): vel_e.append(r['eval_count']/(r['eval_duration']/1e9))
                clave = (modelo, ctx, pos)
                if kv == 'f16': base[clave] = resp
                parecido.append(difflib.SequenceMatcher(None, base.get(clave, resp), resp).ratio())
                log(f'{modelo} {kv:5s} ctx={ctx:5d} aguja={pos:.1f} acierto={ok} resp={resp.strip()[:40]!r} leidos={r.get("prompt_eval_count")}')
            # una respuesta libre para comparar el texto con f16
            try:
                r = api('/api/generate', {'model': modelo, 'prompt': 'Explica en 5 frases como funciona una ecuacion diferencial rigida.',
                                          'stream': False, 'options': {'num_ctx': ctx, 'temperature': 0, 'seed': 1, 'num_predict': 160}})
                libre = r.get('response', '');
                if kv == 'f16': base[(modelo, ctx, 'libre')] = libre
                par_libre = difflib.SequenceMatcher(None, base.get((modelo, ctx, 'libre'), libre), libre).ratio()
                if r.get('eval_duration'): vel_e.append(r['eval_count']/(r['eval_duration']/1e9))
            except Exception as ex: par_libre = float('nan'); log(f'libre ERROR {ex}')
            f = dict(modelo=modelo, cache_kv=kv, contexto=ctx, aciertos_aguja=f'{aciertos}/3', vram_modelo_MB=max(vram) if vram else float('nan'),
                     lectura_tok_s=round(sum(vel_l)/len(vel_l), 1) if vel_l else '', escritura_tok_s=round(sum(vel_e)/len(vel_e), 1) if vel_e and max(vel_e) < 10000 else 'invalida',
                     parecido_aguja_con_f16=round(sum(parecido)/len(parecido), 3) if parecido else '', parecido_texto_libre_con_f16=round(par_libre, 3))
            filas.append(f); log(json.dumps(f, ensure_ascii=False))
        p.kill(); time.sleep(3)
    with open('ollama_res3.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    matar_ollama()
    if estaba:
        app = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Ollama', 'ollama app.exe')
        if os.path.exists(app): subprocess.Popen([app]); log('Ollama vuelto a abrir como estaba.')
    log('LISTO')

if __name__ == '__main__': main()
