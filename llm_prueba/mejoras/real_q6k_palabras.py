import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piezas_k
# Capa final de palabras (151 936 x 1536, Q6_K real, 191 MB): la pieza mas grande, 1 vez por palabra.
def crear():
    return piezas_k.crear_seguro('real_q6k_palabras', ['token_embd.weight'], 1)
