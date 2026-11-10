"""Prueba del servidor PX2 (paso 1: herramientas) contra Ollama (11434), ambos con qwen2.5:1.5b.

Dos partes:
  1. Plantilla: 5 conversaciones (con y sin tools) -> comparar prompt_eval_count (mismas fichas).
  2. Herramientas: 10 preguntas con una herramienta MCP de ejemplo -> comparar tool_calls (nombre y argumentos),
     a temperatura 0.
Escribe registro_servidor_px2.txt.
"""
import json, os, time, urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO = 'qwen2.5:1.5b'

HERRAMIENTA = {
    'type': 'function',
    'function': {
        'name': 'obtener_clima',
        'description': 'Da el clima actual de una ciudad.',
        'parameters': {
            'type': 'object',
            'properties': {
                'ciudad': {'type': 'string', 'description': 'Nombre de la ciudad, por ejemplo Quebec'},
                'unidad': {'type': 'string', 'enum': ['celsius', 'fahrenheit']},
            },
            'required': ['ciudad'],
        },
    },
}

CONVERSACIONES_PLANTILLA = [
    ([{'role': 'user', 'content': 'Hola, como estas?'}], None),
    ([{'role': 'user', 'content': 'Suma 2 y 2.'}], [HERRAMIENTA]),
    ([{'role': 'system', 'content': 'Eres un asistente conciso.'}, {'role': 'user', 'content': 'Que hora es?'}], None),
    ([{'role': 'user', 'content': 'Dime el clima de Quebec.'}], [HERRAMIENTA]),
    ([{'role': 'user', 'content': 'Dime el clima de Quebec.'},
      {'role': 'assistant', 'content': '',
       'tool_calls': [{'function': {'name': 'obtener_clima', 'arguments': {'ciudad': 'Quebec'}}}]},
      {'role': 'tool', 'content': '{"temperatura": -5, "unidad": "celsius"}', 'tool_name': 'obtener_clima'}],
     [HERRAMIENTA]),
]

PREGUNTAS_HERRAMIENTA = [
    'Dime el clima de Quebec.',
    'Cual es la temperatura en Montreal en fahrenheit?',
    'Necesito saber el clima de Paris.',
    'Hola, como estas?',  # borde: no deberia llamar herramienta
    'Dame el clima de Tokio y de Nueva York.',  # borde: dos ciudades
    'Que clima hace en Toronto hoy?',
    'Cuanto es 2 + 2?',  # borde: no deberia llamar herramienta
    'Clima de Vancouver en celsius por favor.',
    'Dime el clima actual de Ottawa.',
    'Como esta el tiempo en Halifax?',
]


def pedir(puerto, messages, tools=None, stream=False):
    d = {'model': MODELO, 'messages': messages, 'stream': stream,
         'options': {'temperature': 0, 'top_k': 1, 'seed': 0, 'num_predict': 128}}
    if tools:
        d['tools'] = tools
    r = urllib.request.urlopen(urllib.request.Request(
        f'http://127.0.0.1:{puerto}/api/chat', json.dumps(d).encode(), {'Content-Type': 'application/json'}),
        timeout=600)
    return json.loads(r.read())


def main():
    lin = [f'PRUEBA SERVIDOR PX2 (herramientas) vs OLLAMA  ({time.strftime("%Y-%m-%d %H:%M")})', '']

    lin.append('== Parte 1: plantilla (prompt_eval_count debe ser igual) ==')
    iguales_plantilla = 0
    for i, (msgs, tools) in enumerate(CONVERSACIONES_PLANTILLA, 1):
        a = pedir(11434, msgs, tools)
        b = pedir(11435, msgs, tools)
        ca, cb = a['prompt_eval_count'], b['prompt_eval_count']
        igual = ca == cb
        iguales_plantilla += igual
        lin.append(f'  conversacion {i}: Ollama {ca} fichas, PX2 {cb} fichas -> {"IGUAL" if igual else "DIFERENTE"}')
    lin += [f'  resultado: {iguales_plantilla} de {len(CONVERSACIONES_PLANTILLA)} iguales', '']

    lin.append('== Parte 2: tool_calls (mismo nombre y argumentos, temperatura 0) ==')
    iguales_tools = 0
    for i, p in enumerate(PREGUNTAS_HERRAMIENTA, 1):
        msgs = [{'role': 'user', 'content': p}]
        a = pedir(11434, msgs, [HERRAMIENTA])
        b = pedir(11435, msgs, [HERRAMIENTA])
        ta = a['message'].get('tool_calls')
        tb = b['message'].get('tool_calls')

        def normal(tc):
            if not tc:
                return None
            return [(t['function']['name'], json.dumps(t['function']['arguments'], sort_keys=True)) for t in tc]
        na, nb = normal(ta), normal(tb)
        igual = na == nb
        iguales_tools += igual
        lin.append(f'  pregunta {i}: {p!r}')
        lin.append(f'    Ollama tool_calls: {ta!r}')
        lin.append(f'    PX2    tool_calls: {tb!r}')
        lin.append(f'    -> {"IGUAL" if igual else "DIFERENTE"}')
    lin += ['', f'  resultado: {iguales_tools} de {len(PREGUNTAS_HERRAMIENTA)} iguales']

    print('\n'.join(lin))
    with open(os.path.join(AQUI, 'registro_servidor_px2.txt'), 'a', encoding='utf-8') as f:
        f.write('\n'.join(lin) + '\n' + '=' * 70 + '\n')


if __name__ == '__main__':
    main()
