# Paquetes de terceros dentro de la PX

Aquí van paquetes hechos por otras personas, **sin cambios**, con su licencia. La PX los usa a través de plugins
propios (carpeta `plugins\`), así nunca se modifica el original.

| Paquete | Autor | Licencia | Qué se usa | Plugins de la PX que lo usan |
| --- | --- | --- | --- | --- |
| `replica-skill` 1.0.0 | Jake Schincariol | MIT (ver `replica-skill\LICENSE`) | las 6 herramientas en Python; las 11 instrucciones (SKILL.md) quedan guardadas para un modelo grande | replica_contraste, replica_resenas, replica_marca, replica_imagenes, replica_paridad, replica_ficha_tienda |

Revisado por Claude el 9 nov 2026: solo biblioteca estándar de Python, sin conexión a internet, sin ejecutar otros
programas; sus 57 pruebas pasan. Licencia MIT: se puede usar, incluso para vender, conservando el aviso del autor.

| anatomy (commit 1482e84, 18 oct 2026) | Ryan (github.com/wheresryan22/anatomy) | MIT | plugin `anatomia` | Necesita Node 20.10+ solo para reconstruir; `scripts/publish.mjs` (sube a la galería de internet) no lo usa la PX |
