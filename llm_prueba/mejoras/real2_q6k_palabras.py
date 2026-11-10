import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piezas_k2
# v2 de la capa de palabras real (Q6_K, 191 MB). Debe ganarle a la v1.
def crear():
    return piezas_k2.crear_seguro('real2_q6k_palabras', ['token_embd.weight'], 1, 'mejora_real_q6k_palabras')
