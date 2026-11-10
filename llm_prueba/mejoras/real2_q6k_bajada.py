import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piezas_k2
# v2 de la bajada real (Q6_K): lectura de 2 bytes y varias filas por grupo. Debe ganarle a la v1.
def crear():
    return piezas_k2.crear_seguro('real2_q6k_bajada', [f'blk.{i}.ffn_down.weight' for i in (0, 1, 5, 6, 7, 8, 9, 10)], 14, 'mejora_real_q6k_bajada')
