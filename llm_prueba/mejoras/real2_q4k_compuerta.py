import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piezas_k2
# v2 de la compuerta real (Q4_K): 64 pesos por hilo y varias filas por grupo. Debe ganarle a la v1.
def crear():
    return piezas_k2.crear_seguro('real2_q4k_compuerta', [f'blk.{i}.ffn_gate.weight' for i in range(8)], 28, 'mejora_real_q4k_compuerta')
