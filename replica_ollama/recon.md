# Mapa de estudio (método Replica): Ollama → servidor PX

Alcance: el servidor local de Ollama (su API HTTP y cómo maneja modelos, memoria y pedidos), no la app de escritorio ni la nube.
Para: Josh. El objetivo es que el servidor PX reemplace a Ollama dentro de la Central LTI sin perder velocidad ni precisión.
Fecha: 2026-11-10.
Regla de sala limpia: se estudió solo la documentación pública. No se leyó ni se copió código de Ollama.

## Fuentes

| # | Fuente | Dónde | Qué dio |
|---|---|---|---|
| 1 | Documentación de la API | github.com/ollama/ollama, `docs/api.md` (commit 8a89b76, 10 nov 2026) | todos los endpoints, parámetros y campos de respuesta |
| 2 | Especificación OpenAPI | mismo repo, `docs/openapi.yaml` | logprobs, top_logprobs |
| 3 | Preguntas frecuentes | `docs/faq.mdx` | keep_alive, cola, paralelo, flash attention, caché K/V, modo sin nube |
| 4 | Largo de contexto | `docs/context-length.mdx` | contexto por defecto según VRAM |
| 5 | Modelfile | `docs/modelfile.mdx` | parámetros y valores por defecto |
| 6 | Compatibilidad OpenAI / Anthropic | `docs/api/openai-compatibility.mdx`, `anthropic-compatibility.mdx` | rutas /v1 |
| 7 | Capacidades | `docs/capabilities/*.mdx` | tools, structured outputs, thinking, embeddings, vision |
| 8 | Código de la Central (de Josh) | `agente/nucleo_agente.py` | la Central usa `/api/chat` con `tools` y `temperature 0.1`; la dirección sale de `OLLAMA_URL` |
| 9 | Mediciones propias | `llm_prueba/registro_servidor_px.txt`, `registro_medir_servidor_px.txt` | velocidad y textos iguales |

## Lo central de Ollama

Recibe una conversación por HTTP local, la pasa por la plantilla del modelo, genera la respuesta ficha por ficha (en trozos o de una vez) y devuelve el texto con sus tiempos.

## "Pantallas" (en un servidor son los endpoints)

| ID | Endpoint | Para qué | Estado en el servidor PX |
|---|---|---|---|
| E01 | POST /api/chat | conversación con mensajes y herramientas | sí, sin herramientas |
| E02 | POST /api/generate | completar texto; prompt vacío carga el modelo; keep_alive 0 lo descarga | sí, sin cargar/descargar |
| E03 | GET /api/tags | modelos instalados | sí |
| E04 | GET /api/version | versión | sí |
| E05 | GET /api/ps | modelos cargados, VRAM, hasta cuándo | no |
| E06 | POST /api/show | detalles, plantilla, parámetros, licencia | no |
| E07 | POST /api/embed | vectores de texto | no |
| E08 | /v1/chat/completions, /v1/models, /v1/embeddings | compatibilidad OpenAI | no |
| E09 | /v1/messages | compatibilidad Anthropic | no |
| E10 | create / copy / delete / pull / push / blobs | gestión de modelos | no (pull y push quedan fuera a propósito) |

## Recorridos

```
F01 La Central pregunta con herramientas
    E01 con tools -> el modelo pide una herramienta (tool_calls) -> la Central la ejecuta
    -> E01 con un mensaje role "tool" -> respuesta final
    borde: el modelo responde sin herramienta; pide dos a la vez; el JSON de la llamada viene mal
F02 Respuesta en trozos
    E01 stream true -> trozos NDJSON con done false -> último trozo con done true y estadísticas
F03 Cargar y descargar
    E02 sin prompt -> modelo cargado; E02 con keep_alive 0 -> done_reason "unload"
```

## Datos (deducidos de la documentación)

```
Pedido de chat   model, messages[role, content, images?, tool_calls?, tool_name?, thinking?],
                 tools?, format?, options{...}, stream (por defecto true), keep_alive (por defecto 5m), think?
Respuesta        model, created_at, message{role, content, tool_calls?}, done, done_reason,
                 total_duration, load_duration, prompt_eval_count, prompt_eval_duration,
                 eval_count, eval_duration (todos en nanosegundos), logprobs? 
Opciones         num_ctx, num_predict (-1 = sin límite), temperature (0.8), top_k (40), top_p (0.9),
                 min_p (0.0), seed, stop[], repeat_penalty (1.0), repeat_last_n (64),
                 presence_penalty, frequency_penalty, draft_num_predict
confianza: alta (documentación oficial)
```

## Datos del servidor de Ollama que importan para la PX

- Contexto por defecto según VRAM: menos de 24 GiB → 4 096 fichas; de 24 a 48 → 32 k; desde 48 → 256 k.
- keep_alive por defecto 5 minutos; acepta "10m", segundos, negativo (siempre cargado) o 0 (descargar).
- Cola: hasta 512 pedidos (`OLLAMA_MAX_QUEUE`); si se llena, error 503.
- Paralelo: 1 pedido a la vez por modelo por defecto (`OLLAMA_NUM_PARALLEL`). Con más, el contexto se multiplica.
- Hasta 3 modelos cargados por GPU (`OLLAMA_MAX_LOADED_MODELS`).
- Flash attention automática si la tarjeta la soporta.
- Caché K/V: f16 por defecto; q8_0 o q4_0 opcionales. La documentación avisa que los modelos con mucho GQA, como Qwen2, pierden más precisión al cuantizarla. Eso respalda la decisión de la PX de guardar K/V en float32.
- Modo solo local: `OLLAMA_NO_CLOUD=1`.

## Matriz de funciones

Ver `features.csv`: 43 funciones: 14 obligatorias, 14 deseables, 10 opcionales y 5 fuera a propósito.
Paridad el 10 nov 2026 (herramienta replica-diff/parity): **46,2 / 100**, obligatorias 10 de 14.

## Fuera de alcance (no se replica)

- Modelos en la nube, búsqueda web y cuenta de ollama.com: es un servicio de la empresa y va contra la regla de todo local.
- Bajar y subir modelos al registro (pull/push): la PX lee el archivo GGUF que Ollama ya bajó.
- Caché K/V cuantizada: va contra la regla de ganar precisión.
- Voz y transcripción.

## Tamaño

Endpoints 10, recorridos 3, entidades 3. Lo difícil: llamar herramientas (formato del modelo), contexto de 4 096 sin perder velocidad, procesar la pregunta por lotes y varios modelos en la misma tarjeta. Tamaño: **M** (unas semanas, por partes).
