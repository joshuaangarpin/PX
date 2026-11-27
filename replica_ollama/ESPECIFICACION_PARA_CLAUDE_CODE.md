# Especificación: servidor PX v2 (lo que falta para reemplazar a Ollama en la Central)

Para Claude Code. Lee primero este archivo, `recon.md` y `features.csv` (en esta carpeta).
Proyecto de Josh (Quebec). Idioma del código, comentarios y mensajes: español.

## Reglas (no negociables)

1. **Sala limpia.** No leas, copies ni traduzcas código de Ollama. Constrúyelo desde el comportamiento descrito aquí y en la documentación pública de la API. Esta especificación es la única referencia de comportamiento.
2. **No se tocan los originales.** `servidor_px.py`, `generar_px2.py` y `generar_px.py` quedan como están. Lo nuevo va en archivos nuevos: `servidor_px2.py`, `SERVIDOR_PX2.bat`, `prueba_servidor_px2.py`, `PRUEBA_SERVIDOR_PX2.bat`.
3. **La PX no pierde velocidad.** Cada cambio se mide en el mismo momento contra el servidor actual y contra Ollama, con reloj de pared (ver "Medir"). Si una función nueva hace más lenta la generación normal, se deja apagada por defecto.
4. **Ganar precisión siempre.** Atención y K/V siguen en float32. No cuantizar la caché.
5. **Todo local.** El servidor escucha solo en 127.0.0.1:11435 y rechaza otros Host. Sin llamadas a internet.
6. **Fallar claro.** Los errores dicen en español qué pasó y cómo resolverlo, con el código HTTP correcto.
7. Python con `py -3` en Windows (tiene numpy y cupy). Los `.bat` se escriben con fin de línea CRLF y `>nul`.

## Dónde está todo (PC de Josh)

- `C:\Users\joshu\dev\px_gpu\llm_prueba\`: servidor actual (`servidor_px.py`), motor (`generar_px2.GeneradorPX32`), kernels (`piezas_k.py`, `piezas_k2.py`) y tokenizador (`pesos_reales\tokenizador.py`).
- Modelo: el GGUF de qwen2.5:1.5b que Ollama ya tiene bajado (`piezas_k.gguf()` lo encuentra).
- Central LTI: `agente/nucleo_agente.py` usa el cliente de Ollama con `chat(model, messages, tools, options={"temperature": 0.1})`. La dirección sale de la variable `OLLAMA_URL`.

## Orden de construcción (de la lista de faltantes de `features.csv`)

### Paso 1. Herramientas (tools) — obligatorio

Comportamiento esperado, igual al de Ollama:
- El pedido trae `tools`: una lista de `{"type": "function", "function": {"name", "description", "parameters": <esquema JSON>}}`.
- Las herramientas se meten en el texto de entrada con la plantilla del propio modelo. **Para obtenerla**, en el PC de Josh: `ollama show qwen2.5:1.5b --template`. Esa plantilla es del modelo (Qwen, Apache 2.0), no de Ollama. Guárdala en `plantilla_qwen25.txt` y reproduce su resultado en Python. Prueba: para 5 conversaciones con y sin herramientas, el texto armado debe dar las mismas fichas que arma Ollama (compáralo con `prompt_eval_count`).
- Si el modelo responde con una llamada en el formato de su plantilla, la respuesta lleva `message.content` vacío (o el texto que haya fuera de la llamada) y `message.tool_calls = [{"function": {"name": ..., "arguments": {<objeto JSON>}}}]`, con `done_reason "stop"`.
- Si el JSON de la llamada viene mal, se devuelve como texto normal. Nunca se inventa una llamada.
- Mensajes de vuelta: `{"role": "tool", "content": "...", "tool_name": "..."}` se ponen en el texto con la plantilla.
- En modo trozos, la llamada a herramienta sale entera en un solo trozo, cuando se cierra.

Aceptación: con el agente real de la Central apuntando a la PX (`OLLAMA_URL=http://127.0.0.1:11435`), 10 preguntas de prueba que usan herramientas MCP dan las mismas `tool_calls` (nombre y argumentos) que con Ollama a temperatura 0.

### Paso 2. Secuencias de parada (`options.stop`) — obligatorio

- Lista de textos. Al aparecer cualquiera en la salida, se corta antes de él, no se incluye y `done_reason` es `"stop"`.
- En modo trozos no se envía texto que podría ser el comienzo de una secuencia de parada hasta saber que no lo es.

Aceptación: pruebas unitarias con secuencias que caen en medio de una ficha y entre dos fichas.

### Paso 3. Estadísticas iguales a Ollama — obligatorio

- `eval_count` debe contar como Ollama. Medido el 10 nov: con el mismo texto, Ollama da 10 y la PX 9. Verifica si Ollama cuenta la ficha de fin; si es así, cuéntala también y cronometra ese paso dentro de `eval_duration`.
- `load_duration`: tiempo real de carga en el primer pedido; 0 después.

Aceptación: para 5 respuestas que terminan solas, `eval_count` de la PX es igual al de Ollama.

### Paso 4. Contexto de 4 096 fichas (`options.num_ctx`) — obligatorio

- Hoy `GeneradorPX32` tiene `Lmax = 1024` fijo. Hay que llevarlo a 4 096 (y aceptar `num_ctx` hasta ese tope; más grande da error 400 claro).
- Riesgo de velocidad: los kernels de atención (`att1f`/`att2f`) recorren K/V en trozos. Con respuestas cortas la velocidad no puede bajar más de un 1 %.
- K/V sigue en float32: con 4 096 fichas, 28 capas, 2 cabezas K/V de 128, ocupa 4 096 × 28 × 2 × 128 × 4 bytes × 2 (K y V) ≈ 235 MB. Comprueba que cabe junto a Ollama en la tarjeta.

Aceptación: un texto de 3 000 fichas da la misma respuesta que Ollama con `num_ctx 4096`, y el juez exacto de CPU (`pesos_reales/referencia_larga.py`) coincide.

### Pasos siguientes (deseables, en este orden)

5. Pregunta por lotes (prefill): procesar la pregunta en bloques en lugar de ficha por ficha. Mide `prompt_eval_duration` contra Ollama.
6. `format: "json"` y esquema JSON: restringir la salida a JSON válido. Mínimo aceptable: validar al final y devolver error claro si no cumple. Mejor: limitar las fichas posibles mientras genera.
7. `logprobs` y `top_logprobs` (la PX ya calcula las probabilidades en `elegir`).
8. `GET /api/ps` y `POST /api/show` con datos reales (VRAM usada, plantilla, parámetros).
9. Cola con límite (512) y error 503 al llenarse.
10. Compatibilidad OpenAI: `/v1/chat/completions`, `/v1/models`.
11. Muestreo (temperature, top_k, top_p, min_p, seed), apagado mientras temperature sea 0.
12. Varios modelos (para los modelos por rama), empezando por Qwen2.5-Math-1.5B, que tiene la misma forma.

## Medir (siempre igual)

- Detener el bucle de noche (PARAR.txt) y cualquier otro servidor PX.
- En la misma corrida, alternando 3 vueltas: Ollama, servidor PX actual, servidor PX2.
- Reloj de pared: tiempo desde enviar el pedido hasta el último byte, con respuestas largas y fijas (`num_predict 256` y una pregunta que no termine antes). Reportar también `eval_duration / eval_count` de cada uno.
- Usar `medir_servidor_px.py` como base: ya separa tarjeta sola, bucle del servidor y costo de pasar fichas a texto (0,02 ms por palabra).
- Escribir el resultado en `registro_servidor_px2.txt` y una fila en `px_gpu\VERSIONES.md`.

## Al terminar cada paso

- Actualiza la columna `clone` de `features.csv` (yes / partial / no) y corre `px_plugins.usar('replica_paridad', {'matriz': 'replica_ollama/features.csv'})` para ver el nuevo puntaje.
- Resumen en español: qué se hizo, qué se midió y qué falta.
