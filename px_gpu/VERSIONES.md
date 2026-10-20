# PX — lista de versiones mejoradas (noche del 18 al 19 de octubre de 2026)

Todas las mediciones se hicieron en el procesador (aquí no hay tarjeta). Las cifras son **evaluaciones de función por cadena o por sistema** (menos es mejor). Entre paréntesis va el **peor error dividido entre lo pedido** (por debajo de 1 cumple; el objetivo es quedar por debajo de 0,5).

Regla para aceptar un cambio: se prueba con **tres grupos de golpes distintos** (0, 1 y 2). El grupo 0 sirve para ajustar y los grupos 1 y 2 solo para comprobar. Solo entra si no empeora en ninguno.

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
