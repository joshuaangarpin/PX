import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piezas_k
# Bajada del MLP (ffn_down, 1536 x 8960, Q6_K real): 14 de las 28 capas la tienen en Q6_K (las otras 14 en Q4_K).
def crear():
    return piezas_k.crear_seguro('real_q6k_bajada', [f'blk.{i}.ffn_down.weight' for i in (0, 1, 5, 6, 7, 8, 9, 10)], 14)
