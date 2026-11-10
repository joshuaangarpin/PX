import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piezas_k
# Compuerta del MLP (ffn_gate, 8960 x 1536, Q4_K real de Ollama), 8 capas distintas. Va 28 veces por palabra (y otras 28 la subida, igual).
def crear():
    return piezas_k.crear_seguro('real_q4k_compuerta', [f'blk.{i}.ffn_gate.weight' for i in range(8)], 28)
