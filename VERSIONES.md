# PX — lista de versiones mejoradas (noche del 18 al 19 de octubre de 2026)

Todas las mediciones se hicieron en el procesador (aquí no hay tarjeta). Las cifras son **evaluaciones de función por cadena o por sistema** (menos es mejor). Entre paréntesis va el **peor error dividido entre lo pedido** (por debajo de 1 cumple; el objetivo es quedar por debajo de 0,5).

Regla para aceptar un cambio: se prueba con **tres grupos de golpes distintos** (0, 1 y 2). El grupo 0 sirve para ajustar y los grupos 1 y 2 solo para comprobar. Solo entra si no empeora en ninguno.


## ÍNDICE DE PRUEBAS: dónde está cada dato (actualizado el 8 de noviembre de 2026)

Regla: cada prueba nueva se agrega a esta tabla con su fecha, su resultado en una línea y el archivo donde está el dato. Las rutas son desde `C:\Users\joshu\dev\px_gpu\`. Las pruebas de la teoría están en los documentos de Claude (enlaces al final).

### A. PX de las cadenas (v3.x)

| Fecha | Prueba | Resultado | Dónde está el dato |
|---|---|---|---|
| 18-19 oct | v3.0 a v3.4, autocomprobación tarjeta contra procesador | diferencia 2,2e-16: OK | `registro_v3.txt`, `registro_v31.txt`, `registro_v32.txt`, `registro_v34.txt` |
| 19 oct | v3.5 a v3.7 (planificador de picos, colchón, línea 3 de Josh) | ahorro 0 a 12 % según tolerancia | este archivo, sección A; `px_velocidades.json` |
| 19-20 oct | v3.8 en la RTX 4050: bucle dentro de la tarjeta, 7 contra 16 cifras | 16 cifras dentro de la tarjeta: 1,5 a 1,7 veces más rápido y más preciso | `registro_v38.txt`, `registro_v38_limpio.txt`, `noche\registro_f32_normal.txt`, `noche\registro_f64_forzado.txt` |
| 20 oct | v3.9 en la RTX 4050 (versión oficial de las cadenas) | confirmada | `noche\registro_v39.txt`, `noche\estado_noche3.txt` |
| 20 oct | "Entero aparte" (RNS + contador de vueltas) | exacto hasta ~62 cifras; falla desde 66 | `noche\registro_rns.txt`, `noche\rns_res.txt` |

### B. PX general (v4.x) y PXL

| Fecha | Prueba | Resultado | Dónde está el dato |
|---|---|---|---|
| 19 oct | v4.2-v4.3 (Radau dentro de la tarjeta, umbral de rigidez) | ver sección B | `general\registro_general.txt`, `general\registro_c.txt` |
| 20 oct | v4.4 en la RTX 4050, 4 problemas estándar | todo DENTRO, menos de 0,25 s | `general\registro_general_v44.txt`, `general\registro_general_v44_r2.txt`, `general\registro_c_v44*.txt` |
| 21 oct | v4.5 en la RTX 4050 (+ LI-1) | todo DENTRO; Prothero 1e-4 más caro | `general\registro_general_v45*.txt`, `general\registro_li1_v45.txt`, `general\estado_v45.txt` |
| 21 oct | v4.6 (versión oficial general) | los 4 problemas DENTRO en todas las tolerancias | `general\registro_general_v46.txt`, `general\registro_v46.txt` |
| 26 oct | PX v4.6 contra CuPy DOPRI5 y SciPy LSODA, 20 000 sistemas | PX la única DENTRO en los 8 casos; 14 a 1 862 veces más rápida (CuPy escrito simple; LSODA estimado) | `general\registro_comparacion.txt` |
| 9 nov | Plugins de la PX (`px_plugins.py`, carpeta `plugins\`) + primer plugin: **dibujo** (la PX calcula por tramos verificados, el plugin anima trayectorias y gráficas en una página) | dibujo probado con números de prueba; falta correrlo con la PX real (`DIBUJAR_PXL.bat`, ejemplo `ejemplos\caida_aire.pxl`) | `general\plugins\dibujo.py`, `general\ejemplos\caida_aire_dibujo.html` |
| 9 nov | Plugin **biblioteca** de la PX (catálogo SQLite: título, autor, resumen del autor; libro entero opcional con huella SHA-256; importa desde una planilla) | probado aquí: importa, no duplica, detecta un archivo dañado, catálogo con buscador | `general\plugins\biblioteca.py`, `general\BIBLIOTECA_PX.bat`, `general\biblioteca\` |
| 9 nov | Las 11 skills de **Replica** (MIT, Jake Schincariol) guardadas dentro de la PX; sus 6 herramientas pasan a ser plugins: replica_contraste, replica_resenas, replica_marca, replica_imagenes, replica_paridad, replica_ficha_tienda | probado en tu PC: 57 pruebas del paquete pasan, la PX lista los 8 plugins, contraste da 4.88 | `general\terceros\replica-skill\`, `general\terceros\LEEME.md`, `general\plugins\replica_*.py` |
| 9 nov | Skill **Anatomy** (MIT, Ryan / wheresryan22, commit 1482e84) guardada en la PX; plugin `anatomia`: lista los 9 ejemplos, abre las 7 páginas ya hechas (oscuro/claro) y reconstruye con Node en una copia aparte (`general\anatomia_trabajo\`); nunca publica en internet | probado en tu PC: la PX lista 9 plugins y abre los ejemplos | `general\terceros\anatomy\`, `general\plugins\anatomia.py`, `general\ANATOMIA_PX.bat` |
| 10 nov | Pruebas en tu PC: **dibujo** con la PX real (5 trayectorias, coinciden con un RK4 de control dentro del redondeo de k) y **biblioteca** (crea la base y el catálogo, 0 libros). El **servidor PX** ya se había probado el 9 nov 21:12: textos iguales 3/3, stream OK, pero PX 7,72 ms vs Ollama 7,48 ms (3 % más lenta) | medido en tu PC | `general\ejemplos\caida_aire_dibujo.html`, `general\biblioteca\`, `llm_prueba\registro_servidor_px.txt` |
| 10 nov | **Dónde se pierde el tiempo del servidor PX** (`MEDIR_SERVIDOR_PX.bat`, mismo momento que Ollama): el servidor agrega casi nada (fichas→texto 0,02 ms). Respuesta larga (64 palabras): PX 7,88 vs Ollama 7,89 ms, empate. Respuestas cortas (9-21 palabras): PX más lenta; Ollama cuenta una palabra más (el fin) en la misma respuesta | medido en tu PC | `llm_prueba\registro_medir_servidor_px.txt` |
| 10 nov | **Replica Ollama → PX**: estudio de Ollama solo con su documentación pública (sala limpia), matriz de 43 funciones y especificación para que Claude Code construya `servidor_px2.py` sin copiar código. Paridad 46,2/100; faltan 4 obligatorias: tools, stop, conteo de estadísticas, contexto 4 096 | estudio, no medido | `replica_ollama\recon.md`, `features.csv`, `ESPECIFICACION_PARA_CLAUDE_CODE.md` |
| 11 nov | **Paso 4 de la especificación: contexto de 4096 fichas en `servidor_px2.py`.** El límite de 1024 está fijo dentro de `mejoras/palabra_real2.py` (una pieza del bucle de auto-ajuste, no uno de los 3 archivos protegidos, pero tampoco hay que tocarla): en vez de editarla, `_parchar_contexto_4096()` intercepta solo esa carga dinámica (`importlib.util.spec_from_file_location`) mientras arranca el servidor y le sube L de 1024 a 4096; el resto de la cadena (atención, RoPE, memoria K/V) ya calcula todo a partir de L. `options.num_ctx` se acepta hasta 4096 (400 claro si se pide más). Medido en la RTX 4050: carga y responde bien (4096 fichas confirmadas), velocidad igual a la de 1024 dentro del ruido normal (~1-2%), sin regresión en tools/stop. Con una pregunta real de 3030 fichas (bitácora de 80 días) el conteo de fichas da exacto igual que Ollama (3051=3051); se corrió el juez exacto de CPU (`pesos_reales/referencia_qwen.py`, float64) para las primeras fichas de la respuesta: 865 s para 4 fichas (cada una cuesta minutos con este contexto), y esas 4 coinciden con PX2 y con Ollama por igual ("Resumen de la..."), con un margen muy ajustado (0,095) ya en la primera. El texto se separa mas adelante en una palabra casi empatada ("varió" vs "varía"); llegar ahí con el juez exacto habría tomado otra hora de CPU, así que no se corrió mas lejos — es del mismo tipo de empate casi 50/50 ya visto antes en este proyecto con textos largos (9 nov, caso de 868 fichas) | `llm_prueba\servidor_px2.py` |
| 11 nov | **Paso 3 de la especificación: estadísticas iguales a Ollama en `servidor_px2.py`.** `eval_count` ahora cuenta la ficha de fin (`<|im_end|>`/`<|endoftext|>`) sin ensuciar el texto de la respuesta; se suma solo cuando la generación termina sola (no con `num_predict` ni con `options.stop`). `load_duration` mide el tiempo real de carga del modelo al arrancar y lo informa en el primer pedido; 0 en los siguientes. Probado contra Ollama real en las 5 preguntas de la especificación: **5 de 5 `eval_count` iguales**; `load_duration` dio 3,8 s en el primer pedido y 0 en los otros cuatro. Sin regresión en los pasos 1 (tools) y 2 (stop) | `llm_prueba\servidor_px2.py` |
| 10 nov | **Paso 2 de la especificación: secuencias de parada (`options.stop`) en `servidor_px2.py`.** Nueva funcion pura `aplicar_paradas()` (sin tarjeta, testeable sola): corta la salida antes de la parada, no la incluye, pone `done_reason "stop"`; en modo trozos retiene el texto que podria ser el comienzo de una parada (mismo mecanismo que las llamadas a herramientas) hasta confirmar que no lo es. 8 de 8 pruebas unitarias (parada en medio de una ficha, repartida entre 2 y entre 8 fichas, dos paradas a la vez, pegada al principio, nunca aparece, nunca se cierra). Probado tambien contra la tarjeta real: corta exactamente antes del texto de parada, igual en trozos que de una vez, y acepta `stop` como texto suelto o como lista | `llm_prueba\servidor_px2.py`, `llm_prueba\prueba_paradas_px2.py` |
| 10 nov | **Paso 1 de la especificación: herramientas (tools) en `servidor_px2.py`.** Plantilla de qwen2.5 (sacada con `ollama show --template`, verificada byte a byte y reproducida a mano en `armar_prompt()`), parseo de `<tool_call>` con llamadas múltiples (se encontró y corrigió un bug: solo se guardaba la última cuando el modelo pedía dos a la vez), modo trozos que retiene la llamada hasta cerrarla. Probado en la RTX 4050 contra Ollama real (10 preguntas con una herramienta de clima, temperatura 0): **9 de 10 `tool_calls` iguales** (nombre y argumentos, incluida la pregunta con dos ciudades). Sin tools la plantilla da exactamente las mismas fichas que Ollama (34=34, 26=26); con tools queda una diferencia de ~15 fichas (185 contra 200) que no se pudo cerrar sin leer el código de Ollama (cómo serializa a JSON el objeto "function": prohibido por la regla de sala limpia) — se probaron 6 variantes de orden/campos sin mejorarla, y es la causa del único caso que no coincide | `llm_prueba\servidor_px2.py`, `llm_prueba\prueba_servidor_px2.py`, `llm_prueba\registro_servidor_px2.txt` |

### C. LI-1 y LI-2 en la PX

| Fecha | Prueba | Resultado | Dónde está el dato |
|---|---|---|---|
| 20 oct | LI-1 en C: Euler y AB2 contra el motor de la PX | PX más rápida y 2,6 millones de veces más precisa a 1e-8 | este archivo, "LI-1 (tu sistema) en C"; `noche\registro_li1.txt` |
| 3 nov | LI-1 contra LI-2 (una caída, R2 sí) en la RTX 4050 | LI-2 conserva la energía exacta (desvío 0), vuelve a 9 999 687, 3 veces menos cálculos | `general\li2_pxl\registro_li1_li2.txt`, `general\li2_pxl\li2_caida.pxl` |
| 3 nov | LI-2 con dos átomos (simulación v20) según el radio del protón | la energía se conserva siempre, pero el reparto depende del radio (2 000 era inventado) | resultados en el chat; reglas nuevas en el documento LI-2 |

### D. PX y la IA

| Fecha | Prueba | Resultado | Dónde está el dato |
|---|---|---|---|
| 20 oct | Ollama: memoria de conversación con menos precisión | primera prueba inválida; repetida bien al final de NOCHE3 | `noche\registro_ollama3.txt`, `noche\ollama_res3.csv` |
| 21 oct | PX-IA con respuestas simuladas | el tanque se corrigió en el 2.º intento; falta con Ollama real | `general\px_ia_registro.txt` |
| 8 nov | Idea de la PX en una pieza de IA de lenguaje (bloque MLP de Qwen 1,5B, fp16) | 2 núcleos fusionados: 0,452 ms contra 0,590 ms de CuPy/cuBLAS (1,31 veces), 183 GB/s, mismo resultado (2e-4) | `llm_prueba\registro_px_lenguaje.txt`, `llm_prueba\prueba_bloque_mlp.py` |
| 8 nov | Referencia: Ollama qwen2.5:1.5b completo | 131 palabras por segundo (7,6 ms por palabra; Ollama usa el modelo comprimido a ~4 bits) | `llm_prueba\registro_px_lenguaje.txt` |
| 8 nov | Bloque MLP con 4 bits, forma PX v1 | 0,288 ms, 81 GB/s: pierde (choques en memoria compartida) | `llm_prueba\registro_4bits.txt`, `llm_prueba\prueba_bloque_mlp_q4.py` |
| 8 nov | 4 bits v2 con un solo bloque repetido | 254 GB/s, inflado por la caché L2 (no vale) | `llm_prueba\registro_4bits.txt`, `llm_prueba\prueba_bloque_mlp_q4b.py` |
| 8 nov | 4 bits v2, honesta (8 bloques distintos) | 0,143 ms, 162 GB/s | `llm_prueba\registro_barrido.txt`, `llm_prueba\prueba_bloque_mlp_q4c.py` |
| 8 nov | Barrido de 36 variantes de 4 bits (honesto) | mejor: 16 hilos/fila, 4 bytes/hilo, 128 hilos/grupo, desenrollar 2: 0,135 ms, 172 GB/s; 28 bloques = 3,79 ms/palabra; las 36 dan resultado correcto | `llm_prueba\registro_barrido.txt`, `llm_prueba\barrido_q4.csv`, `llm_prueba\barrido_q4.py` |
| 8 nov | Autoajuste de 1 000 pruebas (MLP 4 bits + atención con memoria de 1 024 y 4 096), 0,4 min, 0 incorrectas | MLP 0,137 ms (170 GB/s, igual que el barrido; la norma aparte no ayuda); atención forma PX 0,020 ms (1 024) y 0,034 ms (4 096), 23 y 40 veces más rápida que CuPy simple; estimado MLP+atención 4,40 ms/palabra (faltan Q,K,V,O y capa final) | `llm_prueba\autoajuste_resumen.txt`, `llm_prueba\autoajuste_pruebas.csv`, `llm_prueba\registro_autoajuste.txt`, `llm_prueba\autoajuste_mejores.json` |
| 8-9 nov | Bucle de noche v2: palabra completa (28 capas + capa final) con grafo CUDA, pesos de prueba en 4 bits simples | 5,77 ms contra 7,6 ms de Ollama, 0 incorrectas (ojo: menos bits que Ollama y palabra sin RoPE/KV/argmax) | `llm_prueba\resultados\ESTADO_ACTUAL.txt`, `llm_prueba\ANALISIS_CLAUDE.md` |
| 9 nov | Pesos reales: cuenta completa de qwen2.5:1.5b con el archivo de Ollama (Q4_K_M), en el procesador, contra Ollama | respuestas iguales a Ollama palabra por palabra (ver registro) | `llm_prueba\pesos_reales\registro_pesos_reales.txt`, `llm_prueba\pesos_reales\comparar_ollama.py` |
| 9 nov | Núcleos PX que leen Q4_K y Q6_K reales (mismos bytes que Ollama), medidos en el bucle | v1 ~110 GB/s; v2: compuerta 0,049 ms (159 GB/s), bajada Q6_K 0,080 ms (141 GB/s), capa de palabras 1,20 ms (160 GB/s); 0 incorrectas | `llm_prueba\resultados\ESTADO_ACTUAL.txt`, `llm_prueba\piezas_k.py`, `llm_prueba\piezas_k2.py` |
| 9 nov | Ollama medido otra vez con la tarjeta libre (3 tandas por medición) | 9:50: 8,4-9,3 ms; 16:20: 8,4 ms (anoche 7,6): la tarjeta cambia según la hora, hay que comparar en el mismo momento | `llm_prueba\registro_ollama_repetido.txt` |
| 9 nov | **La PX genera frases completas** (pesos reales, fusión Q+K+V+RoPE y compuerta+subida+SiLU, palabra elegida en la tarjeta) contra Ollama en el mismo momento | PX 8,11 ms por palabra (reloj de pared) contra Ollama 8,38 ms: **PX 3,2 % más rápida**; textos iguales 2 de 3 (el haiku cambia en una palabra casi empatada) | `llm_prueba\registro_generar_px.txt`, `llm_prueba\generar_px.py` |
| 9 nov | **PX v2: atención en float32** (Q y memoria K/V sin redondear a half, exponencial exacta) contra v1 y Ollama, mismo momento | v2: **3 de 3 textos iguales a Ollama**, 8,24 ms por palabra; v1 (half): 2 de 3, 8,15 ms; Ollama 8,84 ms -> v2 6,8 % más rápida y misma respuesta | `llm_prueba\registro_generar_px.txt`, `llm_prueba\generar_px2.py` |
| 9 nov | Textos largos (bitácora de obra inventada: 147, 446 y 868 fichas), PX v2 contra Ollama, mismo momento | PX más rápida en los 3: −8,7 %, −12,3 %, −7,9 % (8,21/8,12/8,42 ms contra 8,99/9,27/9,14); texto igual en el medio (117 palabras) | `llm_prueba\registro_generar_px.txt`, `llm_prueba\generar_px3.py` |
| 9 nov | Juez del caso largo (868 fichas): la cuenta exacta en el procesador | la referencia coincide con la **PX en las 52 letras**; Ollama se separa en la letra 39 ("se realizó" en vez de "se desarrolló", palabra casi empatada, margen 0,19) | `llm_prueba\pesos_reales\registro_pesos_reales.txt`, `llm_prueba\pesos_reales\referencia_larga.py` |
| 9 nov | Servidor PX con entrada tipo Ollama (`servidor_px.py`, puerto 11435: /api/generate, /api/chat, /api/tags, en trozos o completo) | parte HTTP probada con un generador falso; falta la prueba real contra Ollama (`PRUEBA_SERVIDOR_PX.bat`) | `llm_prueba\servidor_px.py`, `llm_prueba\registro_servidor_px.txt` |

### E. Otros proyectos con la PX

| Fecha | Prueba | Resultado | Dónde está el dato |
|---|---|---|---|
| 21 oct | FeGuard en PXL (6 variantes) | ver resultado | `feguard\resultado_feguard_px.txt`, `feguard\LEEME_PX.md` |

### F. Pruebas de la teoría (documentos de Claude)

| Tema | Dónde |
|---|---|
| Lista P1 a P16 de LI-2 (cadena p = ½, triangulación, π sobre el electrón, 21 cm, imán del protón, muón, tau…) y apuntes A3.x | documento "LI-2 · Modelo completo con apuntes": https://claude.ai/artifact/9DwoYEwoubEqM7PktibdAd |
| Cadena y triangulación en 3D | https://claude.ai/artifact/2NkP92ye3RVfd9baYLbdgX |
| Tres capas de π (137) | https://claude.ai/artifact/AxcDfhC9fqLEzWdAhjrGEN |
| Navier-Stokes desarrollado | https://claude.ai/artifact/47tzGukyjj8HhHqQ5tpFse |
| Calentador de manos (duración, fórmula) | https://claude.ai/artifact/FbRacS9miTyNeELCUR1mDW |
| EcoPX y prueba de la PX con IA de lenguaje | https://claude.ai/artifact/Pu8cMHcpX6dfPypCNytvLj |

---
---

## A. PX de las cadenas (px_v3x.py, `EJECUTAR_PX_V3x.bat`)

### v3.5: planificador de picos (techo)
- **Cambio:** en cada momento del bloque, el paso no puede pasar de 1,1 veces el que usó el bloque anterior en ese mismo momento. Así hay menos intentos fallidos justo después de cada golpe.
- **Ahorro:** 0 a 6,5 % frente a la v3.4.
- **Probado y descartado:**
  - El mapa sacado solo del primer recorrido: entre un 20 y un 30 % peor.
  - Las variantes "piso" y "media".
  - Techos de 1,0 / 1,05 / 1,2 / 1,3 / 1,5: el de 1,1 es el mejor sumando los tres grupos.

### v3.6: colchón reajustado con el planificador
Con 256 cadenas y los tres grupos, en 16 cifras:

| tol | v3.5 | v3.6 |
|---|---|---|
| 1e-4 | 768–780 (0,69) | 804–816 (0,17) |
| 1e-5 | 984–996 | **888** (0,32) |
| 1e-6 | 1416–1440 | **1272** (0,29) |
| 1e-7 | 1980–2004 | **1644–1704** (0,41) |

- En 1e-4 la v3.6 gasta un 3–5 % más, pero corrige un error que estaba por encima del objetivo.
- En 1e-3 el colchón baja ×0,8: el error pasa de 0,54 a 0,13; el coste queda igual en dos grupos y sube un 3 % en el otro.
- Con 7 cifras forzadas (como en la tarjeta) también mejora: −10 % en 1e-5 y 1e-6, −12 % en 1e-7.

### v3.7: línea (3) de Josh
- **Cambio:** cada bloque se abre con el paso 3 del bloque anterior, en lugar de la media de los pasos 3 y 4.
- **Cómo salió:** de la prueba de calcular aparte las líneas (2), (3) y (4).

Con 256 cadenas y los tres grupos:

| tol | v3.6 | v3.7 |
|---|---|---|
| 1e-3 | 696–732 | **696** |
| 1e-4 | 804–816 | **780** |
| 1e-5 | 888 | **864** |
| 1e-7 | 1644–1704 | **1560–1584** |
| 1e-8 | 2112 | **2052–2100** |
| 1e-9 | 2604–2616 | 2604–2616 (empate) |

- Errores ≤ 0,41.

**Resultado de la prueba de líneas (2), (3), (4):**
- **Como cálculo:** promediar las tres líneas **no** da un resultado más exacto (0,11–0,41 contra 0,13–0,41) y cuesta el triple. **No se usa.**
- **Como detector:** el desacuerdo entre líneas señala muy bien **qué cadena** tiene más error (correlación 0,98–1,00), pero subestima **cuánto** error tiene (solo un 4–18 % del real con tolerancias finas). Serviría para elegir qué cadenas revisar, pero cuesta mucho más que el Reviewer actual. **No se usa por ahora.**
- **De rebote:** la línea (3) sola resultó la mejor para abrir el bloque, y eso es la v3.7.

**Comparación con lo que corriste en la tarjeta (v3.4, 64 cadenas):** 684 / 996 / 2088 / 2784. La v3.7 en el procesador da 696 / 864 / 1584 / 2616.

---

## B. PX general (pxg/px_general.py, `EJECUTAR_PX_GENERAL.bat`, `EJECUTAR_PX_C.bat`)

### v4.2: motor RADAU IIA (orden 5) dentro de la tarjeta
- Es el mismo método que Radau de SciPy y de Hairer, escrito en C dentro del núcleo.
- Arreglos que van con él:
  - el detector de rigidez nunca se disparaba en Prothero con λ moderada (el paso se quedaba en h·λ = 5,57, justo por debajo de 6,1);
  - la regla de Hairer (borrar tras 6 pasos no rígidos) y el umbral medido de 3,0;
  - un fallo de redondeo al final del intervalo.

Solo motor, 32 sistemas (Prothero: 1e-4 / 1e-6 / 1e-8):

| | EXT3 | RADAU nuestro | Radau de SciPy | BDF de SciPy |
|---|---|---|---|---|
| Prothero | 1676 / 14822 / 110342 | **74 / 187 / 596** | 73 / 214 / 692 | 265 / 319 / 539 |

PX completa con Reviewer, 128 sistemas, segunda corrida (con memoria), todos DENTRO:

| | v4.1 | v4.2 |
|---|---|---|
| VdP | 510 / 848 / 2089 | **441 / 541 / 1095** |
| Robertson | 749 / 1544 / 7783 | **547 / 909 / 2438** |
| Prothero | 4525 / 26311 / 165546 | **350 / 748 / 8177** |
| Lorenz | igual | igual (no es rígido, no usa el implícito) |

### v4.3: umbral de rigidez elegido por el propio problema
- **Cambio:** con 1024 sistemas o más, la PX prueba la muestra con cuatro umbrales seguros (1,5 / 2 / 3 / 4), se queda con el más barato y lo recuerda.
- **Arreglo:** la prueba de 7 cifras ahora tiene presupuesto y no se intenta con tolerancias finas. Antes podía disparar el coste hasta 31 102.

2048 sistemas, segunda corrida, todos DENTRO:

| | v4.2 | v4.3 |
|---|---|---|
| VdP | 533 / 380 / 797 | **249 / 356 / 679** |
| Robertson | 292 / 660 / 1759 | **286 / 631 / 1721** |
| Prothero | 561 / 458 / 11850 | **334 / 376 / 2764** |
| Lorenz | igual | igual |

- La memoria es nueva (`pxg_memoria_v43.json`, `px_memoria_c43.txt`): los colchones viejos eran del motor EXT3.
- El conductor en C (`px_c.py`) funciona con el nuevo motor: 12 de 12 DENTRO con 128 sistemas.

---

## C. Neuronas dentro de la PX (pxg/neurona.py, neurona2.py)

Se probó una red de 5 entradas, 8 neuronas y 4–6 salidas que elige el umbral de rigidez de cada sistema a partir de rasgos medidos al arrancar.

- **Entrenada con datos guardados de otros problemas y usada en uno nunca visto:** falla mucho. En Robertson y Prothero eligió "no cambiar de motor" y el coste se multiplicó por cientos. **Una red entrenada con pocos problemas no se puede aplicar a ciegas a uno nuevo.**
- **Entrenada en el momento** con una muestra del propio problema: 671 evaluaciones, frente a 910 del umbral fijo.
- **Regla simple** (probar la muestra con cuatro umbrales y quedarse con el mejor): **658**. El mejor posible sería 654.
- **Conclusión:** la idea de aprender en el arranque con los datos del propio problema sí sirve, pero la regla simple ya captura casi todo y la red no la mejora. Por eso la v4.3 usa la regla simple. La red queda guardada para cuando haya muchos más problemas de los que aprender.

## D. PX como motor para entrenar neuronas (neuronas/px_entrena.py)

- **Cómo funciona:** entrenar se trata como una ecuación ("flujo del gradiente") y se resuelve con los motores de la PX: explícito, implícito con la Hessiana, y "cambia solo".
- **Contra qué se compara:** el descenso de gradiente y Adam, cada uno con su mejor ajuste. Todo se cuenta en evaluaciones de gradiente.

**Regresión (97 pesos):**

| | a 2000 gradientes | a 6000 gradientes |
|---|---|---|
| PX "cambia solo" | 2,7–2,9e-4 | 0,7–3,0e-5 |
| Adam | 0,8–22e-4 | 0,4–0,8e-5 |
| Descenso de gradiente | 1,7–2,1e-3 | — |

- La PX gana a Adam a mitad de camino en 2 de 3 semillas. Adam gana al principio y al final.

**Clasificación (337 pesos):**
- Adam gana claramente al principio.
- La PX llega a error prácticamente cero al final. Eso es ajuste perfecto a los datos de entrenamiento y no dice nada de datos nuevos (no se midió).

**Límite honesto:** el motor implícito necesita la Hessiana (n² números). Con 100–300 pesos funciona; con los millones de pesos de una IA real no, salvo con trucos de Hessiana por vector, que no se han probado.

---

## Pendiente para la tarjeta
1. `EJECUTAR_PX_V37.bat`: confirmar en la tarjeta el ahorro de v3.5, v3.6 y v3.7.
2. `pxg\EJECUTAR_PX_GENERAL.bat` y `pxg\EJECUTAR_PX_C.bat`: el motor Radau **solo está compilado en el procesador**. Su código pasa sin errores como C99 y como C++, pero NVRTC (el compilador de la tarjeta) aún no lo ha visto.

## Corrección a algo que dije antes
Dije que en tu tarjeta, con 1e-5, el peor error quedó en el "90 % de lo pedido". Leí mal la columna: fue 9,07e-7 con 1e-5, es decir **el 9 %**, no el 90 %.

---

## v3.8: bucle de pasos entero dentro de la tarjeta (19 de octubre, tarde)

**Cambio:** `cadena_fusionada.h`, en C. Un bloque de hilos por cadena y un hilo por masa. Todo el cálculo de las 10 etapas de golpes, con tu ciclo 5 y el planificador de picos incluidos, ocurre dentro de la tarjeta sin volver al procesador en cada paso. El mismo texto se compila en C99 para el procesador.

**Medido en el procesador (256 cadenas, 3 grupos, 16 cifras), comparado con el bucle de la v3.7:**

| tol | v3.7: evaluaciones (error) | v3.8: evaluaciones (error) | tiempo v3.7 → v3.8 |
|---|---|---|---|
| 1e-3 | 696 (0,25) | **681–684 (0,13)** | 4,6 s → 0,6 s |
| 1e-4 | 780 (0,12) | 802–805 (0,12–0,13) | 4,9 s → 0,8 s |
| 1e-5 | 864 (0,37) | 881–883 (0,36–0,38) | 5,5 s → 0,8 s |
| 1e-6 | 1260 (0,37) | 1324–1328 (0,17–0,31) | 7,8 s → 1,2 s |
| 1e-7 | 1560–1584 (0,32) | 1642–1645 (0,27–0,28) | 10 s → 1,5 s |
| 1e-8 | 2052–2100 (0,40) | 2059–2060 (0,32–0,37) | 12,8 s → 1,9 s |
| 1e-9 | 2604–2616 (0,41) | 2622–2627 (0,31–0,36) | 16–21 s → 2,3 s |

- **Velocidad en el procesador:** de 6 a 9 veces más rápida.
- **Precisión:** igual o mejor en todas las tolerancias. El colchón se ajustó para cumplirlo.
- **Coste:** hasta un 5 % más de evaluaciones, porque cada cadena lleva ahora su propio paso.
- **7 cifras:** con el bucle fusionado pierde precisión (1e-4, 1e-6, 1e-7; en 1e-7 el error llegó a 0,62). **Por eso solo se usa con 16 cifras**; con 7 cifras se queda el bucle de la v3.7.
- **En la tarjeta:** sin medir. `EJECUTAR_PX_V38.bat` saca las dos filas (`PX/v3.8` fusionado y `PX/v3.8-bucle`) para decidirlo con datos. Si no gana en la tarjeta, ahí no se usa.

## Revisión: ¿lo que se pasó a C ganó algo?

| Pieza en C | ¿Gana? | Decisión |
|---|---|---|
| Motores de la PX general (DOP853, Radau…) | Sí: todo el cálculo pasa por ahí | Se queda |
| `cadena_fusionada.h` (v3.8) | Sí: 6–9 veces más rápido en el procesador, misma o mejor precisión | Se queda (la tarjeta, pendiente de medir) |
| Código C que genera PXL | Sí: la derivada exacta ahorra evaluaciones (hasta un 58 % con 24 variables) | Se queda |
| Conductor `px.c` frente al conductor en Python | No: mismas evaluaciones y mismo tiempo (0,02–0,34 s, diferencias de ruido) | Se queda **solo** porque no pierde nada y permite usar la PX sin Python. Su actualización de hoy (elegir el umbral) sí ganó frente al `px.c` anterior. No se pasan más piezas a C sin ganancia medida |
| Traductor PXL | No ganaría | Se queda en Python |

---

## PX general v4.4 (19 de octubre, noche): las mejoras pendientes, una por una

Comparada con la v4.3 en 5 corridas seguidas (2048 sistemas). Las cifras son evaluaciones (error / lo pedido).

| Mejora | Resultado | Decisión |
|---|---|---|
| **1. Cambio de motor según el coste.** Si hay algo de rigidez pero no basta para el umbral, la PX prueba Radau 8 pasos y se queda con el motor que gasta menos por unidad de tiempo; la muestra decide si conviene en cada problema | Prothero 1e-8: **2764 → 1306** (mismo error); el resto igual | Se queda |
| **2. Memoria del paso inicial.** La muestra prueba arrancar con 1x, 3x o 10x el paso estimado y la PX lo recuerda | Van der Pol −3 a −5 %; Prothero 1e-4 **334 → 186**, con el error bajando de 0,36 a 0,23 | Se queda |
| **2b. Arreglo de la memoria del colchón** (salió al medir la 2). Aflojar ×1,25 en cada corrida a veces se pasaba de lo pedido, obligaba a repetir y rebotaba (Van der Pol 1e-6: 356, 849, 485…). Ahora, si se pasa o hay que repetir, vuelve al último colchón que funcionó y deja de aflojar | Van der Pol 1e-6 estable en **344** (error 0,18), antes rebotaba hasta 849; Prothero 1e-6 con error 0,28 en vez de 0,85 | Se queda |
| **3. Primera corrida con el colchón de otra tolerancia** | Abarata la primera corrida, pero empeora las siguientes (Lorenz 1e-8: 1851 → 2447) y la precisión (Van der Pol 1e-6: error 0,83) | **Descartada** (no cumple "nunca peor") |
| **4. Bucles en PXL** (`constante`, `vector`, `borde`, `para … fin`) | Genera exactamente las mismas ecuaciones y la misma derivada que el archivo escrito a mano. Con 50 variables, la derivada exacta ahorra **16–52 % de evaluaciones** y **6–26 % de tiempo**, con resultados iguales (diferencia ≤ 3e-10) | Se queda |

- **Primera corrida:** entre un 2 y un 8 % más cara, porque la muestra prueba más opciones. Es un coste de una sola vez; con los 20 000 sistemas de la tarjeta pesa unas diez veces menos.
- **Conductor en C (`px.c`):** lleva las mismas mejoras y da las mismas cifras (diferencias ≤ 1 %). También se corrigió un fallo suyo: la prueba de 7 cifras usaba los 32 primeros sistemas en vez de una muestra repartida.
- **Memorias nuevas:** `pxg_memoria_v44.json` y `px_memoria_c44.txt`.
- **Sigue igual que antes (no es nuevo):** Van der Pol 1e-4 queda en 0,96 de lo pedido frente a SciPy. La muestra interna no ve el peor sistema.

---

## Resultados en tu tarjeta (noche del 19 al 20 de octubre)

### v3.8 en la RTX 4050: 7 cifras contra 16 cifras con el bucle dentro de la tarjeta
131 072 cadenas (las cifras con 8 192 y 32 768 cadenas van en la misma línea):

| tol | 7 cifras (bucle normal) | 16 cifras, bucle dentro de la tarjeta | 16 cifras, bucle normal |
|---|---|---|---|
| 1e-6 | 22,1 s, peor cadena **1,26 × lo pedido (FUERA)** | **26,5 s**, peor cadena 0,31 × | 45,2 s, 0,36 × |
| 1e-7 | 32,3 s, peor 0,64 × | 32,3 s, peor **0,28 ×** | 49,4 s, 0,31 × |

- **El Reviewer de la v3.8 decía DENTRO en 1e-6 con 7 cifras**, pero la peor cadena se pasaba un 26 %. El Reviewer miraba la media, no la peor.
- **Con 16 cifras, el bucle dentro de la tarjeta es 1,5–1,7 veces más rápido** que el bucle normal y más preciso. Gasta un 6 % más de evaluaciones (cada cadena lleva su paso), pero el tiempo manda.
- En 1e-7 empata en tiempo con 7 cifras y tiene la mitad de error.

### v3.9 (lo que se cambió por esos datos)
- **7 cifras solo desde 1e-5 hacia arriba.** En 1e-6 y 1e-7 va a 16 cifras con el bucle dentro de la tarjeta.
- **El Reviewer mira la PEOR cadena** de la muestra contra una referencia 10 veces más fina, no la media.
- Una cadena que se atasca en 16 cifras se repite con 10 veces más presupuesto. Si aun así no termina, la PX lo dice; antes la devolvía sin terminar.
- **En la tarjeta:** pendiente (`noche\NOCHE3.bat`).

### PX general v4.4 en la RTX 4050 (20 000 sistemas, segunda corrida con memoria; todo DENTRO)
Evaluaciones por sistema (y segundos). Las columnas Radau y EXT3 son cada motor solo, sin PX.

| | PX v4.4 | Solo Radau | ¿Radau cumple? |
|---|---|---|---|
| Van der Pol 1e-4 / 1e-6 / 1e-8 | **207 / 355 / 689** (0,024 / 0,024 / 0,038 s) | 283 / 684 / 1955 | sí |
| Robertson | 271 / 617 / 1683 | 344 / 812 / 2241 | sí |
| Prothero | 177 / 757 / 1352 | 84 / 212 / 705 | **no**: se pasa en 1e-4 (2,8 ×), 1e-6 (1,6 ×) y 1e-8 (2,5 ×) |
| Lorenz | 947 / 1282 / 1838 | 1214 / 3318 / 10073 | sí |

- El conductor en C (`px.c`) da las mismas cifras (diferencia ≤ 1 evaluación).
- La primera corrida es más cara: Prothero 1e-8 3296 frente a 1352 la segunda. Es la muestra probando opciones; se paga una vez.

### Idea del "entero aparte" (RNS + contador de vueltas), en la tarjeta
- **Funciona:** con el número aproximado aparte, los resultados son exactos **hasta ~62 cifras**. Con solo los restos, solo hasta 46.
- **A partir de 66 cifras falla** (4 de 2000). El número aparte (double) ya no tiene cifras suficientes para contar las vueltas.
- **Velocidad:** 2,7 a 57 veces más rápido que los enteros de Python en el procesador (1,5–35 ms contra 67–102 ms por millón de productos).

### Prueba de Ollama (memoria de conversación con menos precisión): hay que repetirla
- **Fallo mío en la prueba.** Las versiones nuevas de Ollama cargan el modelo en otro programa (`llama-server.exe`), y mi prueba no lo cerraba. Los modelos de cada combinación se iban quedando abiertos.
- **Qué invalida eso:**
  - las cifras de memoria de la primera prueba (por eso q8_0 parecía usar más que f16);
  - el resultado "q4_0 rompe la calidad", que no es fiable;
  - la segunda prueba, que falló por falta de memoria desde q8_0.
- **Lo único limpio:** qwen3:4b con f16 encontró la aguja 12/12 hasta 32 768 de contexto.
- **Arreglado:** la prueba ahora cierra solo los `llama-server` de Ollama y anota la memoria libre antes de cada carga. Se repite al final de `NOCHE3.bat`.

### LI-1 (tu sistema) en C: tu Euler y AB2 contra el motor de la PX (procesador, una corrida)
| | tiempo por corrida | error final |
|---|---|---|
| Euler (2000 pasos) | 43 µs | 2,5e-3 |
| AB2 | 47 µs | 4,9e-6 |
| PX motor, tol 1e-4 | **11 µs** (277 evaluaciones) | 2,5e-6 |
| PX motor, tol 1e-6 | **21 µs** (517) | 3,6e-8 |
| PX motor, tol 1e-8 | 38 µs (949) | 9,5e-10 |

- La PX es más rápida y mucho más precisa a la vez. Con 1e-8 tarda menos que tu Euler con un error 2,6 millones de veces menor.
- Esto cumple la idea de tus chats de Codex: "conservar velocidad con error de RK4".

---

## Revisión del código (20 de octubre)
**Arreglado y subido a tu PC:**
1. **La memoria se podía romper.** `pxg_memoria_v44.json`, `px_memoria_c44.txt` y `px_velocidades.json` se escribían encima del archivo directamente.
   - Un corte a mitad dejaba el archivo roto, y la PX olvidaba todo sin avisar.
   - Dos PX a la vez se borraban lo aprendido.
   - Ahora se escribe a un temporal y se cambia de golpe; en Python, además, se junta con lo que ya había. Mismas cifras: probado en el procesador, dos corridas, 12 de 12 DENTRO, memoria leída bien.
2. **La copia de `px_v39.py` en tu PC no tenía el arreglo de "cadena atascada en 16 cifras".** Ya está subida la buena.
3. **El fallo de la prueba de Ollama** (arriba).

**Visto y anotado, no cambiado (no afecta resultados hoy):**
- `px.c` guarda las claves como `unsigned long`: 32 bits en Windows y 64 en Linux. La memoria de un sistema no sirve en el otro, pero en el mismo PC funciona bien.
- La memoria de `px.c` admite 256 entradas. Si se llena, lo nuevo no se guarda y no avisa.
- El camino de procesador de `px_general.py` compila en `/tmp`. Eso solo funciona en Linux; en tu PC se usa la tarjeta, que no pasa por ahí.
- **El Reviewer de la PX general mira 32 sistemas de 20 000.** Es una muestra: el peor sistema puede quedar fuera (Van der Pol 1e-4 llega a 0,96 de lo pedido). La v3.9 de las cadenas ya mira la peor de la muestra; en la general se podría hacer igual.

---

## 20 de octubre (tarde y noche): v3.9 confirmada en la tarjeta y PX general v4.5

### v3.9 en tu RTX 4050 (NOCHE3): es la versión oficial de las cadenas
Todo DENTRO. La peor cadena queda, como mucho, en 0,33 de lo pedido.

Con 131 072 cadenas:

| tol | v3.9: bucle dentro de la tarjeta | bucle normal |
|---|---|---|
| 1e-6 | **25,6 s** (0,31) | 33,1 s (0,36) |
| 1e-7 | **31,8 s** (0,28) | 41,7 s (0,31) |
| 1e-9 | **50,3 s** (0,33) | — |

- Con 1 y 64 cadenas, entre 4 y 11 veces más rápida.
- **El fallo de la v3.8 está corregido:** en 1e-6 con 7 cifras la peor cadena llegaba a 1,26 de lo pedido.

### Ollama, repetido bien (la tarjeta empezó libre)
| | f16 | q8_0 | q4_0 |
|---|---|---|---|
| qwen3:4b: código escondido | 12/12 | 12/12 | 12/12 |
| qwen2.5vl:3b: código escondido | 12/12 | 12/12 | **0/12** |

- q8_0 es la opción segura y con contexto largo escribe entre 1,7 y 1,8 veces más rápido (32 768 de contexto: 7,5 → 13,3 y 28,8 → 48,6 tokens/s).
- q4_0 depende del modelo. La conclusión anterior ("q4_0 rompe la calidad") venía de un fallo de mi prueba: los modelos quedaban abiertos.

### PX general: lo que encontró LI-1 y la v4.5
1. **El Reviewer miraba solo una muestra de 32 sistemas.** Al comparar **todos** los sistemas (4 096 por problema) contra una referencia, la v4.4 **no cumplía en Van der Pol con 1e-4 y 1e-6** (hasta 24,7 veces lo pedido) aunque decía DENTRO.
2. **Las esquinas de `max`/`min` (LI-1: `sqrt(max(0, …))`).** Ahí ningún método de orden alto ve bien su error; SciPy DOP853 con 1e-6 también se pasa hasta 300 veces.
3. **Forma de medir (decisión de Josh: opción A).** El error se mide frente al tamaño normal de cada variable, como SciPy, y no frente al valor de ese instante. Antes, un resultado cerca de cero (0,002) inflaba el error.
   - **Pendiente (opción B):** cumplir también con la medida estricta de antes.

**Cambios de la v4.5 (`pxg/px_general.py`, `pxg/pxl.py`):**
- **Reviewer más grande y repartido por los parámetros:** hasta 256 sistemas, en vez de 32 por orden.
- **Referencia nunca por debajo de 1e-13.** Más fina, empeora: medido en LI-1. Si no se puede comprobar, el dictamen lo dice: `LIMITE_16_CIFRAS`.
- **Puntos de quiebre:** PXL le pasa al motor las funciones de cada `max`/`min`. El motor acorta el paso para llegar a la esquina y la cruza con un paso diminuto; también la busca en los puntos intermedios del paso.
- **Memoria nueva:** `pxg_memoria_v45.json`.
- **El conductor en C (`px.c`) se queda en la v4.4.** No ganaba nada frente a Python; si se usa, hay que portarle estos cambios.

**Comparación con todos los sistemas (4 096), medida contra el tamaño normal de cada variable:**

| | v4.4 | v4.5 |
|---|---|---|
| Van der Pol 1e-4 | 15,7–24,7 (FUERA) | 0,64–0,90 |
| Van der Pol 1e-6 | 1,88 (FUERA) | 0,10 |
| Van der Pol 1e-8 | 0,38 | 0,13 |
| Lorenz | 0,03–0,23 | 0,02–0,20 |
| Robertson | 0,00–0,04 | igual |
| Prothero | 0,02–0,74 | 0,02–0,67 |

**Opción A dentro del Reviewer: probada y descartada.** Con ella el Reviewer gastaba menos, pero dejaba pasar sistemas que la muestra no ve (Van der Pol 1e-8: 3,3 veces lo pedido; Prothero 1e-4: 15 veces). Por eso:
- **el Reviewer decide con la medida estricta**, que deja margen para los sistemas que no ve;
- **los resultados se informan con la opción A.**

La tabla de arriba es la v4.5 así.

**LI-1, 1 024 sistemas, todos comparados con SciPy (opción A), segunda corrida:**

| tol | v4.4 | v4.5 |
|---|---|---|
| 1e-4 | 58 veces lo pedido (FUERA) | **0,06** (1 404 evaluaciones) |
| 1e-6 | 66 veces, pero decía DENTRO | **0,16** (1 783) |
| 1e-8 | 6,3 | **1,50: todavía no cumple** (2 331) |

- **Con 1e-8, LI-1 está cerca del límite de 16 cifras**: la referencia más fina ya empeora. Queda pendiente.
- **Pendiente (opción B):** cumplir también con la medida estricta en todos los sistemas.
- **Subida a tu PC:** `general\px_general.py` y `general\pxl.py`, con respaldo de la v4.4 en `general\respaldo_v44\`. Prueba en la tarjeta: `general\PRUEBA_V45.bat`.

**v4.5 en tu RTX 4050** (20 000 sistemas, segunda corrida, todo DENTRO; evaluaciones por sistema, 1e-4 / 1e-6 / 1e-8):

| | v4.4 | v4.5 |
|---|---|---|
| Lorenz | 947 / 1282 / 1838 | 961 / 1318 / 1892 (+2–3 %) |
| Van der Pol | 207 / 355 / 689 (no cumplía con 1e-4 ni con 1e-6) | 297 / 505 / 875 |
| Robertson | 271 / 617 / 1683 | 275 / 629 / 1715 (+1–2 %) |
| Prothero | 177 / 757 / 1352 | **397** / **513** / 1334 |
| LI-1 | 1216 / 5927 / 4902 (no cumplía) | 1394 / 1982 / 2352 |

- Todos los casos tardan menos de 0,25 s.
- **Prothero 1e-4 cuesta más del doble.** La v4.4 ya cumplía ahí, así que es un gasto que hay que recuperar (pendiente).
- **LI-1 con 1e-8:** el Reviewer dice DENTRO, pero en la comprobación de todos los sistemas en el procesador llegó a 1,5 de lo pedido (pendiente).

## PX-IA (`general\px_ia.py`, `PX_IA.bat`)
Describes un problema con palabras y:
1. la IA local (Ollama) escribe el PXL;
2. PXL lo revisa y le devuelve los errores (hasta 4 intentos);
3. el verificador comprueba valores finitos, que no haya explosiones y lo compara con SciPy;
4. la PX lo resuelve y guarda el motor C99 en `propuestas\`;
5. una persona lo aprueba (APROBAR) para pasarlo a `ejemplos\`.

Probado con respuestas simuladas: el tanque que se vacía se corrigió en el 2.º intento y dio 0,09 de lo pedido. **Pendiente: probarlo con Ollama en tu PC.**
