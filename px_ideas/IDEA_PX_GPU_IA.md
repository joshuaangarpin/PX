# Idea: PX en tarjetas gráficas (VRAM) para IA — 17 oct 2026

Origen: PX (patente CA 3,324,737) controla recursos heterogéneos; la IA en GPU tiene los mismos recursos.

1. Precisión mixta adaptativa: elegir FP32/FP16/BF16/FP8/FP4 según el error medido (como el colchón autocalibrado).
   Competidores: NVIDIA AMP (autocast), Transformer Engine (FP8 con escalado automático).
2. Motor para modelos de difusión (imágenes/video): el muestreo resuelve una ecuación paso a paso.
   PX aportaría: autocalibración, memoria de paso entre bloques, elección de motor.
   Competidores: Euler, Heun (EDM/Karras), DPM-Solver++ 2M, UniPC, RK45.
   Medida justa: número de evaluaciones de la red (NFE) para la misma calidad.
3. Reparto VRAM / memoria normal como recurso heterogéneo.

Pendiente: consultar a agente de patentes si las reivindicaciones cubren estos usos.
Hallazgo previo: float32 en CPU no fue más rápido; en GPU sí debería serlo (comprobar).
