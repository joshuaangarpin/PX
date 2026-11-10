"""SERVIDOR PX: la PX-IA con la misma entrada que Ollama, para que cualquier programa le hable igual.

Escucha SOLO en http://127.0.0.1:11435 (Ollama usa el 11434; los dos pueden estar abiertos).
Entiende lo mismo que Ollama:
  GET  /api/tags       -> lista con el modelo de la PX
  GET  /api/version
  POST /api/generate   -> {"model", "prompt", "system"?, "raw"?, "stream"? (por defecto true), "options": {"num_predict"}}
  POST /api/chat       -> {"model", "messages": [{"role", "content"}], "stream"?, "options"?}
Responde con los mismos campos que Ollama (response / message, done, done_reason, eval_count, eval_duration en ns...).

Motor: generar_px2.GeneradorPX32 (pesos reales Q4_K/Q6_K del archivo de Ollama, atencion float32, grafo CUDA).
Limites honestos de esta version:
  - siempre elige la palabra mas probable (temperatura 0): 'temperature', 'top_k', 'top_p', 'seed' se ignoran;
  - memoria de 1 024 fichas en total (pregunta + respuesta);
  - un pedido a la vez (la tarjeta es una sola); solo el modelo qwen2.5:1.5b.
Para medir bien, detener el bucle de noche mientras se usa (comparten la tarjeta).
No cambia ningun archivo existente. Uso: SERVIDOR_PX.bat
"""
import json, os, sys, time, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import generar_px2 as G2
import piezas_k
from tokenizador import Tokenizador

HOST, PUERTO = '127.0.0.1', int(os.environ.get('PUERTO_PX', '11435'))
NOMBRE = 'qwen2.5:1.5b-px'
SISTEMA_POR_DEFECTO = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
FIN = (151643, 151645)

GEN = None
TK = None


def plantilla(mensajes):
    """misma plantilla de chat que usa Ollama para qwen2.5 (sin herramientas)."""
    if not mensajes or mensajes[0].get('role') != 'system':
        mensajes = [{'role': 'system', 'content': SISTEMA_POR_DEFECTO}] + list(mensajes)
    t = ''.join(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n" for m in mensajes)
    return t + '<|im_start|>assistant\n'


def ahora():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z')


def generar(texto, n_max):
    """genera palabra por palabra; devuelve (iterador de trozos de texto, estadisticas al final)."""
    gen, tk = GEN, TK
    ids = tk.codificar(texto)
    libre = gen.Lmax - len(ids)
    if libre < 1:
        raise ValueError(f'la pregunta tiene {len(ids)} fichas y la memoria de la PX es de {gen.Lmax}: acortala')
    n = libre if (n_max is None or n_max < 0) else min(n_max, libre)
    s = gen.pz.s
    est = {'prompt_eval_count': len(ids), 'eval_count': 0, 'done_reason': 'length'}

    def trozos():
        t0 = time.perf_counter()
        with s:
            gen.est.set(np.array([ids[0], 0], np.int32), stream=s)
            for t in ids[1:]:
                gen.grafo.launch(s)
                gen.est[0:1].set(np.array([t], np.int32), stream=s)
            gen.grafo.launch(s)
            tok = int(gen.est[0:1].get(stream=s)[0])
            t1 = time.perf_counter()
            est['prompt_eval_duration'] = int((t1 - t0) * 1e9)
            salida, dicho = [], ''
            while True:
                if tok in FIN:
                    est['done_reason'] = 'stop'; break
                salida.append(tok)
                txt = tk.texto(salida)
                if not txt.endswith('�'):            # no cortar una letra a medias (UTF-8)
                    nuevo, dicho = txt[len(dicho):], txt
                    if nuevo:
                        yield nuevo
                if len(salida) >= n:
                    break
                gen.grafo.launch(s)
                tok = int(gen.est[0:1].get(stream=s)[0])
            final = tk.texto(salida)
            if len(final) > len(dicho):
                yield final[len(dicho):]
        est['eval_count'] = len(salida)
        est['eval_duration'] = int((time.perf_counter() - t1) * 1e9)
        est['total_duration'] = int((time.perf_counter() - t0) * 1e9)
    return trozos(), est


class Manejador(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *a):
        print(f'[{time.strftime("%H:%M:%S")}] {self.command} {self.path} {fmt % a}', flush=True)

    def _host_ok(self):
        h = (self.headers.get('Host') or '').split(':')[0]
        return h in ('127.0.0.1', 'localhost', '')

    def _json(self, codigo, obj):
        b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(codigo)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {'error': 'solo se aceptan pedidos de este computador'})
        if self.path.rstrip('/') == '/api/tags':
            return self._json(200, {'models': [{'name': NOMBRE, 'model': NOMBRE, 'modified_at': ahora(),
                                                'details': {'family': 'qwen2', 'parameter_size': '1.5B',
                                                            'quantization_level': 'Q4_K_M', 'motor': 'PX v2 (atencion float32)'}}]})
        if self.path.rstrip('/') == '/api/version':
            return self._json(200, {'version': 'px-0.1'})
        if self.path.rstrip('/') in ('', '/'):
            b = b'Servidor PX funcionando'
            self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
            return
        self._json(404, {'error': f'no existe {self.path}'})

    def do_POST(self):
        if not self._host_ok():
            return self._json(403, {'error': 'solo se aceptan pedidos de este computador'})
        ruta = self.path.rstrip('/')
        if ruta not in ('/api/generate', '/api/chat'):
            return self._json(404, {'error': f'no existe {self.path}'})
        try:
            largo = int(self.headers.get('Content-Length') or 0)
            pedido = json.loads(self.rfile.read(largo) or b'{}')
        except Exception as e:
            return self._json(400, {'error': f'el pedido no es JSON valido: {e}'})
        op = pedido.get('options') or {}
        n_max = op.get('num_predict', pedido.get('num_predict'))
        stream = pedido.get('stream', True)
        chat = ruta == '/api/chat'
        try:
            if chat:
                texto = plantilla(pedido.get('messages') or [])
            elif pedido.get('raw'):
                texto = pedido.get('prompt', '')
            else:
                msgs = ([{'role': 'system', 'content': pedido['system']}] if pedido.get('system') else []) + \
                       [{'role': 'user', 'content': pedido.get('prompt', '')}]
                texto = plantilla(msgs)
            trozos, est = generar(texto, n_max)
        except ValueError as e:
            return self._json(400, {'error': str(e)})

        def pieza(txt, done):
            base = {'model': pedido.get('model', NOMBRE), 'created_at': ahora(), 'done': done}
            if chat:
                base['message'] = {'role': 'assistant', 'content': txt}
            else:
                base['response'] = txt
            if done:
                base.update({k: est.get(k) for k in ('done_reason', 'total_duration', 'prompt_eval_count',
                                                       'prompt_eval_duration', 'eval_count', 'eval_duration')})
                base['load_duration'] = 0
            return base

        try:
            if stream:
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()

                def enviar(obj):
                    b = (json.dumps(obj, ensure_ascii=False) + '\n').encode('utf-8')
                    self.wfile.write(f'{len(b):X}\r\n'.encode() + b + b'\r\n'); self.wfile.flush()
                for t in trozos:
                    enviar(pieza(t, False))
                enviar(pieza('', True))
                self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
            else:
                txt = ''.join(trozos)
                self._json(200, pieza(txt, True))
        except (BrokenPipeError, ConnectionResetError):
            print('El programa que pregunto se desconecto antes de terminar.', flush=True)


def main():
    global GEN, TK
    print('Preparando la PX (pesos reales del archivo de Ollama, grafo CUDA)...', flush=True)
    g = piezas_k.gguf()
    TK = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
    GEN = G2.GeneradorPX32()
    srv = HTTPServer((HOST, PUERTO), Manejador)
    print(f'Servidor PX listo en http://{HOST}:{PUERTO}  (modelo {NOMBRE}; memoria {GEN.Lmax} fichas; temperatura 0).', flush=True)
    print('Para usarlo en un programa hecho para Ollama: cambiar 11434 por 11435. Para salir: cerrar esta ventana.', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
