# PX — motor de cálculo en GPU, con IA

Proyecto de Josh (Quebec). La PX resuelve muchos sistemas de ecuaciones a la vez en la tarjeta gráfica NVIDIA (CUDA). Además corre un modelo de lenguaje con sus propios kernels (PX-IA) y se extiende con plugins.

## Qué hay en cada carpeta

| Carpeta / archivo | Qué es | Versión oficial |
|---|---|---|
| `px_gpu.py`, `px_cuda.py` | primeras versiones (GPU con CuPy, luego kernels CUDA) | v1, v2 |
| `px_v3*.py`, `px_gpu/px_v35-37.py` | **PX de las cadenas**: de v3.0 a v3.9 | **v3.9** (`px_v39.py`) |
| `noche/`, `px_cola.py`, `cadena_fusionada.h` | bucle de noche, cola y cadena fusionada de la v3.9 | v3.9 |
| `general/` | **PX general**: cualquier sistema de ecuaciones (DOP853 y Radau IIA en la tarjeta), lenguaje **PXL** (`pxl.py`) y revisor | **v4.6** (`general/px_general.py`) |
| `general/respaldo_v41`, `_v44`, `_v45` | copias de las versiones anteriores de la PX general | — |
| `llm_prueba/` | **PX-IA**: pesos reales del archivo de Ollama (Q4_K/Q6_K), kernels propios, generación de frases y servidor tipo Ollama (`servidor_px.py`, puerto 11435) | — |
| `general/plugins/`, `general/px_plugins.py` | plugins: dibujo, biblioteca, Replica (6), Anatomy | — |
| `general/terceros/` | código de otros autores con su licencia MIT (Replica, Anatomy). Ver `general/terceros/LEEME.md` | — |
| `replica_ollama/` | estudio de Ollama y especificación del servidor PX v2 para Claude Code | — |
| `congelado_2026-10-20/` | copia congelada de las versiones oficiales del 20 oct 2026 | — |
| `VERSIONES.md` | índice de todas las pruebas y resultados, con fechas | — |

## Versiones en Git

La rama `main` tiene toda la historia: un commit por versión, con su fecha. Además, cada versión tiene su propia rama:
`version/v1-gpu`, `version/v2-cuda`, de `version/v3.0` a `version/v3.9`, `version/v4.0`, `version/v4.1`, `version/v4.4`, `version/v4.5`, `version/v4.6`, `version/px-ia`, `version/plugins-dibujo`, `version/plugins-biblioteca`, `version/plugins-replica-anatomy` y `version/replica-ollama`.

## Qué se necesita para correrla

- Windows con tarjeta **NVIDIA** y CUDA (se probó en una RTX 4050 Laptop).
- Python 3 con `numpy`, `scipy` y `cupy` (CUDA 12). En Windows los `.bat` usan `py -3`.
- Para `general/px_c.py` (motor en C): `gcc` en Linux o `zig` en Windows. Compila `px.c` en `px.dll`.
- Para la **PX-IA**: [Ollama](https://ollama.com) instalado y el modelo bajado con `ollama pull qwen2.5:1.5b`. La PX lee ese mismo archivo GGUF desde la carpeta de modelos de Ollama.

## Lo que no está en Git (y se vuelve a crear solo)

- `*.npy`: resultados de referencia. Cada programa los recalcula si no existen; la primera vez tarda más.
- `*.dll`, `*.lib`, `*.pdb`: se compilan desde `general/px.c`.
- `llm_prueba/resultados/`, `general/monitor_px.csv`: registros del bucle de noche.
- `*.zip`, `*.sqlite`, `general/biblioteca/libros/`: copias, la base de la biblioteca y los libros guardados (se crean al usar `BIBLIOTECA_PX.bat`).

## Reglas del proyecto

- Ganar precisión siempre; la PX no pierde velocidad. Las mejoras van en archivos aparte, sin romper la versión que funciona.
- Medir siempre en el mismo momento contra la referencia (Ollama, SciPy o el juez exacto en CPU).
- Todo local: el servidor PX escucha solo en 127.0.0.1.
