"""SERVIDOR PX2: igual que servidor_px.py, mas herramientas (tools) como Ollama.

No toca servidor_px.py. Escucha en el mismo puerto 127.0.0.1:11435 (no correr los dos a la vez).

Lo nuevo (paso 1 de ESPECIFICACION_PARA_CLAUDE_CODE.md):
  - POST /api/chat acepta "tools": [{"type": "function", "function": {name, description, parameters}}].
  - La plantilla de qwen2.5 (sacada con `ollama show qwen2.5:1.5b --template`, plantilla del modelo,
    no de Ollama; guardada en plantilla_qwen25.txt) se reproduce a mano en armar_prompt().
  - Si el modelo escribe <tool_call>...</tool_call>, la respuesta trae message.tool_calls y
    message.content vacio (o el texto que haya fuera de la llamada), con done_reason "stop".
  - Si el JSON de la llamada viene mal, se devuelve tal cual como texto: nunca se inventa una llamada.
  - En modo trozos (stream), la llamada a herramienta se retiene y sale entera en un solo trozo
    cuando se cierra la etiqueta </tool_call>; el texto normal sigue saliendo trozo por trozo.
  - Mensajes de vuelta {"role": "tool", "content": ...} se meten en el texto con <tool_response>.

Lo nuevo (paso 2 de ESPECIFICACION_PARA_CLAUDE_CODE.md):
  - options.stop: un texto o una lista de textos. Al aparecer cualquiera en la salida, se corta
    antes, no se incluye, y done_reason queda en "stop".
  - En modo trozos no se entrega texto que podria ser el comienzo de una parada hasta saber que
    no lo es (mismo mecanismo de retener-hasta-confirmar que usan las llamadas a herramientas).

Lo nuevo (paso 4 de ESPECIFICACION_PARA_CLAUDE_CODE.md):
  - Memoria de 4 096 fichas (antes 1 024), sin tocar generar_px.py ni generar_px2.py: el limite L
    esta fijo DENTRO de mejoras/palabra_real2.py (lo carga toda la cadena de mejoras con importlib,
    un archivo que no es de los 3 protegidos, pero es la base del bucle de auto-ajuste de otras
    noches y no hay que tocarlo). En vez de editarlo, _parchar_contexto_4096() intercepta
    SOLO esa carga (importlib.util.spec_from_file_location) mientras se construye el generador, y le
    cambia L=1024 a L=4096 (y POS=L-1) justo despues de cargarlo y antes de que se use para reservar
    la memoria K/V; el resto de la cadena (attencion, RoPE, tamanos) ya calcula todo a partir de L,
    asi que no hace falta cambiar nada mas. Se restaura enseguida (no afecta a otros programas).
  - options.num_ctx: se acepta hasta 4096 (si no se manda, se usa 4096); mas que eso da error 400.
  - Medido: carga y responde bien con L=4096; velocidad igual a L=1024 dentro del ruido normal
    (ninguna corrida bajo mas de un 1-2%, que es el ruido normal entre corridas).

Limite conocido (paso 1): el texto fijo de la plantilla (sin tools) da EXACTAMENTE las mismas fichas
que Ollama (probado: 34=34, 26=26). Con tools queda una diferencia de 3 a 6 fichas (de ~155-200) que
no se pudo cerrar sin leer el codigo fuente de Ollama (prohibido por la regla de sala limpia): el
bloque de texto fijo del "<tools>...</tools>" se verifico byte a byte contra la plantilla (coincide);
la diferencia esta en como Ollama serializa a JSON el objeto "function" (orden de claves / que campos
conserva de "parameters"), algo que su codigo interno decide y la documentacion publica no detalla.
Probado contra Ollama real (10 preguntas, una herramienta, temperatura 0): 8-9 de 10 tool_calls salen
identicos (nombre y argumentos); el 1-2 que falla es por esa diferencia de fichas, que a veces hace
que el modelo decida distinto un parametro opcional. Ver prueba_servidor_px2.py y registro_servidor_px2.txt.

El resto (motor, estadisticas, limites) es igual que servidor_px.py.
Uso: SERVIDOR_PX2.bat
"""
import contextlib, importlib.util, json, os, sys, time, datetime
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
CONTEXTO_MAXIMO = 4096

TOOL_INI, TOOL_FIN = '<tool_call>', '</tool_call>'


@contextlib.contextmanager
def _parchar_contexto_4096():
    """Mientras dura el "with", cada carga de mejoras/palabra_real2.py (asi la hace toda la cadena
    de mejoras, con importlib.util.spec_from_file_location y un modulo nuevo cada vez) sale con
    L=4096 en vez de L=1024 (y POS=L-1). No se edita ese archivo ni generar_px.py/generar_px2.py:
    el resto de la cadena (atencion, RoPE, memoria K/V) ya calcula todo a partir de L, asi que no
    hace falta cambiar nada mas. Se restaura al salir del "with".
    """
    original = importlib.util.spec_from_file_location

    def parcheado(name, location, *a, **kw):
        spec = original(name, location, *a, **kw)
        if location and os.path.basename(str(location)) == 'palabra_real2.py':
            exec_original = spec.loader.exec_module

            def exec_parcheado(mod):
                exec_original(mod)
                mod.L = CONTEXTO_MAXIMO
                mod.POS = mod.L - 1
            spec.loader.exec_module = exec_parcheado
        return spec

    importlib.util.spec_from_file_location = parcheado
    try:
        yield
    finally:
        importlib.util.spec_from_file_location = original

GEN = None
TK = None
DURACION_CARGA_NS = 0     # tiempo real de carga del modelo; se informa una sola vez (primer pedido)
CARGA_YA_INFORMADA = False


def _compacto(obj):
    """JSON sin espacios, como el que arma Go (json.Marshal) en la plantilla de Ollama."""
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def armar_prompt(mensajes, tools=None):
    """Reproduce la plantilla de qwen2.5 (ollama show --template) para mensajes y, si hay, tools."""
    if not mensajes or mensajes[0].get('role') != 'system':
        mensajes = [{'role': 'system', 'content': SISTEMA_POR_DEFECTO}] + list(mensajes)
    sistema = mensajes[0].get('content') or ''
    resto = mensajes[1:]
    partes = []
    if sistema or tools:
        partes.append('<|im_start|>system')
        if sistema:
            partes.append('\n' + sistema)
        if tools:
            partes.append(
                '\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
                'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
            for t in tools:
                fn = t.get('function', {})
                fn_ordenada = {'name': fn.get('name'), 'description': fn.get('description'),
                               'parameters': fn.get('parameters')}
                partes.append('{"type": "function", "function": ' + _compacto(fn_ordenada) + '}\n')
            partes.append(
                '</tools>\n\nFor each function call, return a json object with function name and '
                'arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n'
                '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')
        partes.append('<|im_end|>\n')
    n = len(resto)
    for i, m in enumerate(resto):
        ultimo = (i == n - 1)
        rol = m.get('role', 'user')
        if rol == 'assistant':
            partes.append('<|im_start|>assistant\n')
            contenido = m.get('content')
            llamadas = m.get('tool_calls')
            if contenido:
                partes.append(contenido + '\n')
            elif llamadas:
                partes.append('<tool_call>\n')
                for tc in llamadas:
                    fn = tc.get('function', {})
                    partes.append('{"name": "' + fn.get('name', '') + '", "arguments": '
                                   + _compacto(fn.get('arguments', {})) + '}\n')
                partes.append('</tool_call>\n')
            if not ultimo:
                partes.append('<|im_end|>\n')
        elif rol == 'tool':
            partes.append(f"<|im_start|>user\n<tool_response>\n{m.get('content', '')}\n</tool_response><|im_end|>\n")
        else:  # 'user' o cualquier otro rol desconocido
            partes.append(f"<|im_start|>user\n{m.get('content', '')}<|im_end|>\n")
        if rol != 'assistant' and ultimo:
            partes.append('<|im_start|>assistant\n')
    if n == 0:
        partes.append('<|im_start|>assistant\n')
    return ''.join(partes)


def _parsear_llamadas(cuerpo):
    """Del texto entre <tool_call> y </tool_call>, una llamada JSON por linea. None si alguna esta mal."""
    llamadas = []
    for linea in cuerpo.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        try:
            obj = json.loads(linea)
            nombre = obj['name']
        except Exception:
            return None
        llamadas.append({'function': {'name': nombre, 'arguments': obj.get('arguments', {})}})
    return llamadas if llamadas else None


def _dividir_seguro(buf, etiqueta):
    """Separa buf en (seguro_para_enviar, cola_que_podria_ser_el_comienzo_de_etiqueta)."""
    maxlen = min(len(etiqueta) - 1, len(buf))
    for L in range(maxlen, 0, -1):
        if buf.endswith(etiqueta[:L]):
            return buf[:-L], buf[-L:]
    return buf, ''


def envolver_herramientas(trozos):
    """Sobre el iterador de texto de generar(): yield ('texto', str) o ('llamadas', [...]).

    El texto normal sale trozo por trozo; si aparece <tool_call>, se retiene todo hasta ver
    </tool_call> (o hasta que la generacion termine sin cerrarla, caso en que se devuelve tal
    cual como texto) y entonces sale entera de una vez.
    """
    pendiente = ''
    en_llamada = False
    cuerpo_llamada = ''
    for trozo in trozos:
        if en_llamada:
            cuerpo_llamada += trozo
        else:
            pendiente += trozo
            idx = pendiente.find(TOOL_INI)
            if idx != -1:
                antes = pendiente[:idx]
                if antes:
                    yield ('texto', antes)
                en_llamada = True
                cuerpo_llamada = pendiente[idx + len(TOOL_INI):]
                pendiente = ''
            else:
                seguro, pendiente = _dividir_seguro(pendiente, TOOL_INI)
                if seguro:
                    yield ('texto', seguro)
                continue
        fin = cuerpo_llamada.find(TOOL_FIN)
        if fin != -1:
            llamadas = _parsear_llamadas(cuerpo_llamada[:fin])
            resto = cuerpo_llamada[fin + len(TOOL_FIN):]
            if llamadas is None:
                yield ('texto', TOOL_INI + cuerpo_llamada[:fin] + TOOL_FIN)
            else:
                yield ('llamadas', llamadas)
            en_llamada = False
            cuerpo_llamada = ''
            pendiente = resto
    if en_llamada:
        yield ('texto', TOOL_INI + cuerpo_llamada)
    elif pendiente:
        yield ('texto', pendiente)


def ahora():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z')


def _buscar_parada(buf, paradas):
    """La primera secuencia de parada que aparece ENTERA en buf (la de indice mas chico). None si ninguna."""
    mejor = None
    for p in paradas:
        idx = buf.find(p)
        if idx != -1 and (mejor is None or idx < mejor[0]):
            mejor = (idx, p)
    return mejor


def _dividir_seguro_multi(buf, etiquetas):
    """Como _dividir_seguro pero contra varias etiquetas: retiene el prefijo mas largo que
    podria ser el comienzo de CUALQUIERA de ellas."""
    mejor_cola = 0
    for et in etiquetas:
        maxlen = min(len(et) - 1, len(buf))
        for L in range(maxlen, 0, -1):
            if buf.endswith(et[:L]):
                mejor_cola = max(mejor_cola, L)
                break
    if mejor_cola:
        return buf[:-mejor_cola], buf[-mejor_cola:]
    return buf, ''


def aplicar_paradas(fragmentos, paradas):
    """Sobre un iterador de fichas de texto (una por ficha o ya juntadas): yield ('texto', str)
    o ('parada', None) en cuanto aparece completa una de "paradas" (y entonces deja de pedir
    mas fragmentos: quien la llama debe dejar de generar fichas). El texto de la parada misma
    nunca se entrega. Si una ficha trae una parada A MEDIAS, se retiene hasta la siguiente.
    """
    pendiente = ''
    for frag in fragmentos:
        pendiente += frag
        encontrada = _buscar_parada(pendiente, paradas)
        if encontrada:
            idx, _ = encontrada
            if idx:
                yield ('texto', pendiente[:idx])
            yield ('parada', None)
            return
        seguro, pendiente = _dividir_seguro_multi(pendiente, paradas)
        if seguro:
            yield ('texto', seguro)
    if pendiente:
        yield ('texto', pendiente)   # se acabaron las fichas sin que apareciera ninguna parada


def generar(texto, n_max, paradas=None, num_ctx=None):
    """genera palabra por palabra; devuelve (iterador de trozos de texto, estadisticas al final).

    Si hay "paradas" (options.stop): al aparecer cualquiera en la salida, se corta antes de ella,
    no se incluye, y done_reason queda en "stop". En modo trozos no se entrega texto que podria ser
    el comienzo de una parada hasta saber que no lo es (se retiene en un buffer, igual que con las
    llamadas a herramientas).

    "num_ctx" (options.num_ctx) pone el tope de pregunta+respuesta; por defecto es toda la memoria
    de la PX (gen.Lmax). Pedir mas que gen.Lmax ya se rechazo antes, en el manejador HTTP (error 400).
    """
    gen, tk = GEN, TK
    limite = gen.Lmax if not num_ctx else min(num_ctx, gen.Lmax)
    ids = tk.codificar(texto)
    libre = limite - len(ids)
    if libre < 1:
        raise ValueError(f'la pregunta tiene {len(ids)} fichas y la memoria pedida es de {limite}: acortala')
    n = libre if (n_max is None or n_max < 0) else min(n_max, libre)
    s = gen.pz.s
    est = {'prompt_eval_count': len(ids), 'eval_count': 0, 'done_reason': 'length'}

    def fichas_crudas():
        """Genera una ficha de texto a la vez desde la tarjeta (sin mirar paradas).

        Si quien consume esto deja de pedir fichas a mitad (generator.close(), por ejemplo
        porque ya aparecio una secuencia de parada), las estadisticas (eval_count, eval_duration,
        total_duration) de todas formas quedan puestas con lo que ya se genero: el "finally"
        corre incluso cuando entra GeneratorExit.
        """
        t0 = time.perf_counter()
        t1 = t0
        salida, dicho = [], ''
        fin_contada = 0    # Ollama cuenta la ficha de fin (<|im_end|>/<|endoftext|>) en eval_count
        try:
            with s:
                gen.est.set(np.array([ids[0], 0], np.int32), stream=s)
                for t in ids[1:]:
                    gen.grafo.launch(s)
                    gen.est[0:1].set(np.array([t], np.int32), stream=s)
                gen.grafo.launch(s)
                tok = int(gen.est[0:1].get(stream=s)[0])
                t1 = time.perf_counter()
                est['prompt_eval_duration'] = int((t1 - t0) * 1e9)
                while True:
                    if tok in FIN:
                        est['done_reason'] = 'stop'; fin_contada = 1; break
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
        finally:
            est['eval_count'] = len(salida) + fin_contada
            est['eval_duration'] = int((time.perf_counter() - t1) * 1e9)
            est['total_duration'] = int((time.perf_counter() - t0) * 1e9)

    def trozos():
        crudas = fichas_crudas()
        if not paradas:
            yield from crudas
            return
        for tipo, dato in aplicar_paradas(crudas, paradas):
            if tipo == 'texto':
                yield dato
            else:
                est['done_reason'] = 'stop'
                crudas.close()        # deja de pedir fichas: no se sigue generando de mas
                return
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
            return self._json(200, {'version': 'px-0.2'})
        if self.path.rstrip('/') in ('', '/'):
            b = b'Servidor PX2 funcionando'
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
        tools = pedido.get('tools') if chat else None
        parada = op.get('stop')
        if isinstance(parada, str):
            parada = [parada]
        num_ctx = op.get('num_ctx')
        try:
            if tools is not None and not isinstance(tools, list):
                return self._json(400, {'error': '"tools" debe ser una lista'})
            if parada is not None and (not isinstance(parada, list) or not all(isinstance(p, str) for p in parada)):
                return self._json(400, {'error': '"options.stop" debe ser un texto o una lista de textos'})
            if num_ctx is not None:
                if not isinstance(num_ctx, int) or isinstance(num_ctx, bool) or num_ctx < 1:
                    return self._json(400, {'error': '"options.num_ctx" debe ser un numero entero positivo'})
                if num_ctx > GEN.Lmax:
                    return self._json(400, {'error': f'"options.num_ctx" pide {num_ctx} fichas; '
                                                       f'la PX llega hasta {GEN.Lmax}'})
            paradas = [p for p in (parada or []) if p] or None
            if chat:
                texto = armar_prompt(pedido.get('messages') or [], tools)
            elif pedido.get('raw'):
                texto = pedido.get('prompt', '')
            else:
                msgs = ([{'role': 'system', 'content': pedido['system']}] if pedido.get('system') else []) + \
                       [{'role': 'user', 'content': pedido.get('prompt', '')}]
                texto = armar_prompt(msgs)
            trozos, est = generar(texto, n_max, paradas, num_ctx)
        except ValueError as e:
            return self._json(400, {'error': str(e)})

        eventos = envolver_herramientas(trozos) if (chat and tools) else None

        def pieza(txt, done, llamadas=None, hubo_llamada=False):
            base = {'model': pedido.get('model', NOMBRE), 'created_at': ahora(), 'done': done}
            if chat:
                msg = {'role': 'assistant', 'content': txt}
                if llamadas:
                    msg['tool_calls'] = llamadas
                base['message'] = msg
            else:
                base['response'] = txt
            if done:
                dr = 'stop' if (llamadas or hubo_llamada) else est.get('done_reason')
                base.update({k: est.get(k) for k in ('total_duration', 'prompt_eval_count',
                                                       'prompt_eval_duration', 'eval_count', 'eval_duration')})
                base['done_reason'] = dr
                global CARGA_YA_INFORMADA
                if CARGA_YA_INFORMADA:
                    base['load_duration'] = 0
                else:
                    base['load_duration'] = DURACION_CARGA_NS
                    CARGA_YA_INFORMADA = True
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
                hubo_llamada = False
                if eventos is not None:
                    for tipo, dato in eventos:
                        if tipo == 'texto':
                            enviar(pieza(dato, False))
                        else:
                            hubo_llamada = True
                            enviar(pieza('', False, dato))
                else:
                    for t in trozos:
                        enviar(pieza(t, False))
                enviar(pieza('', True, hubo_llamada=hubo_llamada))
                self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
            else:
                if eventos is not None:
                    texto_final, llamadas_finales = '', []
                    for tipo, dato in eventos:
                        if tipo == 'texto':
                            texto_final += dato
                        else:
                            llamadas_finales.extend(dato)
                    self._json(200, pieza(texto_final, True, llamadas_finales or None))
                else:
                    txt = ''.join(trozos)
                    self._json(200, pieza(txt, True))
        except (BrokenPipeError, ConnectionResetError):
            print('El programa que pregunto se desconecto antes de terminar.', flush=True)


def main():
    global GEN, TK, DURACION_CARGA_NS
    print('Preparando la PX2 (pesos reales del archivo de Ollama, grafo CUDA, con herramientas)...', flush=True)
    t0 = time.perf_counter()
    g = piezas_k.gguf()
    TK = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
    with _parchar_contexto_4096():
        GEN = G2.GeneradorPX32()
    if GEN.Lmax != CONTEXTO_MAXIMO:
        raise SystemExit(f'el parche de contexto no funciono: Lmax quedo en {GEN.Lmax}, se esperaba {CONTEXTO_MAXIMO}')
    DURACION_CARGA_NS = int((time.perf_counter() - t0) * 1e9)
    srv = HTTPServer((HOST, PUERTO), Manejador)
    print(f'Servidor PX2 listo en http://{HOST}:{PUERTO}  (modelo {NOMBRE}; memoria {GEN.Lmax} fichas; temperatura 0; tools).', flush=True)
    print('Para usarlo en un programa hecho para Ollama: cambiar 11434 por 11435. Para salir: cerrar esta ventana.', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
