# -*- coding: utf-8 -*-
"""Paso 1 de "pesos reales": la cuenta completa de qwen2.5:1.5b con los pesos
REALES del archivo de Ollama, en el procesador (numpy, float32), y comparacion
palabra por palabra contra Ollama con temperatura 0.

No toca la PX ni el bucle de noche, ni el archivo del modelo (solo lectura).
Si la referencia da las mismas palabras que Ollama, ya tenemos la "cuenta
correcta" contra la que se comprueban despues los nucleos PX.

Uso: python referencia_qwen.py   (o REFERENCIA_PESOS_REALES.bat)
"""
import glob, json, os, sys, time, urllib.request
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from gguf_mini import GGUF

MODELO = 'qwen2.5:1.5b'
N_PALABRAS = int(os.environ.get('N_PALABRAS', '16'))
PREGUNTAS = [
    '¿Cuál es la capital de Francia?',
    'Explica en una frase qué es una viga de acero.',
    'Write a haiku about winter in Quebec.',
]


# ---------- localizar el archivo del modelo de Ollama ----------
def ruta_modelo():
    base = os.environ.get('OLLAMA_MODELS', os.path.join(os.path.expanduser('~'), '.ollama', 'models'))
    man = os.path.join(base, 'manifests', 'registry.ollama.ai', 'library', 'qwen2.5', '1.5b')
    if not os.path.exists(man):
        raise SystemExit(f'No encuentro el modelo {MODELO} en {man}. Ejecuta: ollama pull {MODELO}')
    capas = json.load(open(man, encoding='utf-8'))['layers']
    dig = [c['digest'] for c in capas if c['mediaType'].endswith('.model')][0]
    return os.path.join(base, 'blobs', dig.replace(':', '-'))


# ---------- texto <-> numeros (para mostrar las palabras) ----------
def decodificador(tokens):
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}

    def texto(ids):
        out = bytearray()
        for i in ids:
            t = tokens[i]
            if t.startswith('<|') and t.endswith('|>'):
                out += t.encode(); continue
            out += bytes(inv.get(ch, ord('?')) for ch in t)
        return out.decode('utf-8', 'replace')
    return texto


# ---------- la cuenta de qwen2 ----------
class Qwen2:
    def __init__(self, g):
        m = g.meta
        self.g = g
        self.L = m['qwen2.block_count']
        self.H = m['qwen2.embedding_length']
        self.nq = m['qwen2.attention.head_count']
        self.nkv = m['qwen2.attention.head_count_kv']
        self.D = self.H // self.nq
        self.eps = m['qwen2.attention.layer_norm_rms_epsilon']
        self.base = m['qwen2.rope.freq_base']
        self.normas = {n: g.tensor(n) for n in g.tensores if g.tensores[n][0] == 'F32'}
        self.cache = {}

    def W(self, nombre):
        # Se descuantiza en float32 cada vez (no se guarda en memoria: ~6 GB si se guardara todo)
        return self.g.tensor(nombre)

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + self.eps).astype(np.float32) * w

    def rope(self, x, pos):
        # Qwen2 usa la rotacion "NEOX" (mitad y mitad), base 1e6
        d2 = self.D // 2
        inv = self.base ** (-np.arange(d2, dtype=np.float64) * 2 / self.D)
        ang = np.outer(pos, inv)                               # (T, D/2)
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x1, x2 = x[..., :d2], x[..., d2:]
        c, s = c[:, None, :], s[:, None, :]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def embed(self, ids):
        tipo, forma, crudo = self.g.crudo('token_embd.weight')
        # descuantizar solo las filas pedidas (cada fila = H pesos)
        from gguf_mini import BLOQUE, deq_q6_k, deq_q4_k, deq_q8_0
        pb, bb = BLOQUE[tipo]
        fb = self.H // pb * bb
        deq = {'Q6_K': deq_q6_k, 'Q4_K': deq_q4_k, 'Q8_0': deq_q8_0}[tipo]
        return np.stack([deq(crudo[i * fb:(i + 1) * fb]) for i in ids]).astype(np.float32)

    def paso(self, ids, pos0):
        """Procesa varios numeros de una vez (la pregunta) o uno solo (cada palabra nueva)."""
        T = len(ids)
        pos = np.arange(pos0, pos0 + T)
        x = self.embed(ids)
        for l in range(self.L):
            p = f'blk.{l}.'
            h = self.rms(x, self.normas[p + 'attn_norm.weight'])
            q = h @ self.W(p + 'attn_q.weight').T + self.normas[p + 'attn_q.bias']
            k = h @ self.W(p + 'attn_k.weight').T + self.normas[p + 'attn_k.bias']
            v = h @ self.W(p + 'attn_v.weight').T + self.normas[p + 'attn_v.bias']
            q = self.rope(q.reshape(T, self.nq, self.D), pos)
            k = self.rope(k.reshape(T, self.nkv, self.D), pos)
            v = v.reshape(T, self.nkv, self.D)
            K0, V0 = self.cache.get(l, (np.zeros((0, self.nkv, self.D), np.float32),) * 2)
            K, V = np.concatenate([K0, k]), np.concatenate([V0, v])
            self.cache[l] = (K, V)
            S = K.shape[0]
            grupo = self.nq // self.nkv
            Kq = np.repeat(K, grupo, axis=1)                   # (S, nq, D)
            Vq = np.repeat(V, grupo, axis=1)
            punt = np.einsum('thd,shd->hts', q, Kq) / np.sqrt(self.D)
            mascara = (np.arange(S)[None, :] > (pos[:, None]))  # no mirar el futuro
            punt = np.where(mascara[None], -np.inf, punt)
            punt = np.exp(punt - punt.max(-1, keepdims=True))
            punt /= punt.sum(-1, keepdims=True)
            o = np.einsum('hts,shd->thd', punt, Vq).reshape(T, self.H)
            x = x + o @ self.W(p + 'attn_output.weight').T
            h = self.rms(x, self.normas[p + 'ffn_norm.weight'])
            gate = h @ self.W(p + 'ffn_gate.weight').T
            up = h @ self.W(p + 'ffn_up.weight').T
            x = x + (gate / (1 + np.exp(-gate)) * up) @ self.W(p + 'ffn_down.weight').T
        h = self.rms(x[-1:], self.normas['output_norm.weight'])
        nombre_salida = 'output.weight' if 'output.weight' in self.g.tensores else 'token_embd.weight'
        return (h @ self.W(nombre_salida).T)[0]               # puntajes de las 151 936 palabras

    def generar(self, ids, n):
        self.cache = {}
        logits = self.paso(ids, 0)
        pos, salida, margenes = len(ids), [], []
        for _ in range(n):
            top2 = np.argsort(logits)[-2:]
            t = int(top2[-1])
            salida.append(t)
            margenes.append(float(logits[top2[-1]] - logits[top2[-2]]))
            if t in (151643, 151645):
                break
            logits = self.paso([t], pos)
            pos += 1
        return salida, margenes


# ---------- Ollama ----------
def ollama(texto, n):
    datos = json.dumps({'model': MODELO, 'prompt': texto, 'raw': True, 'stream': False,
                        'options': {'temperature': 0, 'top_k': 1, 'seed': 0, 'num_predict': n,
                                    'num_gpu': 0, 'num_ctx': 8192}}).encode()
    req = urllib.request.Request('http://127.0.0.1:11434/api/generate', data=datos,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ruta = ruta_modelo()
    print(f'Modelo: {ruta}')
    g = GGUF(ruta)
    texto_de = decodificador(g.meta['tokenizer.ggml.tokens'])
    red = Qwen2(g)
    lineas, resumen = [], []
    for preg in PREGUNTAS:
        prompt = f'<|im_start|>user\n{preg}<|im_end|>\n<|im_start|>assistant\n'
        try:
            r = ollama(prompt, N_PALABRAS)
        except Exception as e:
            raise SystemExit(f'No pude hablar con Ollama ({e}). Abre Ollama y vuelve a intentar.')
        ctx = r.get('context')
        if not ctx:
            raise SystemExit('Ollama no devolvio "context" (los numeros de las palabras); hace falta otra forma de comparar.')
        n_ol = r.get('eval_count', 0)
        ids_preg, ids_ol = ctx[:len(ctx) - n_ol], ctx[len(ctx) - n_ol:]
        t0 = time.time()
        ids_ref, marg = red.generar(ids_preg, len(ids_ol))
        dt = time.time() - t0
        iguales = 0
        for a, b in zip(ids_ref, ids_ol):
            if a != b: break
            iguales += 1
        total = min(len(ids_ref), len(ids_ol))
        ok = iguales == total
        lineas += [f'PREGUNTA: {preg}',
                   f'  numeros de la pregunta: {len(ids_preg)}',
                   f'  Ollama:     {texto_de(ids_ol)!r}',
                   f'  Referencia: {texto_de(ids_ref)!r}',
                   f'  iguales: {iguales} de {total} palabras  -> {"IGUAL" if ok else "DIFERENTE"}  ({dt:.0f} s en el procesador)',
                   f'  margen mas chico entre 1a y 2a opcion: {min(marg[:total]) if marg else 0:.3f}', '']
        if not ok:
            lineas.insert(-1, f'  primera diferencia en la palabra {iguales+1}: Ollama {ids_ol[iguales]} '
                              f'{texto_de([ids_ol[iguales]])!r} vs referencia {ids_ref[iguales]} {texto_de([ids_ref[iguales]])!r} '
                              f'(margen ahi {marg[iguales]:.3f}: si es chico, es empate por redondeo, no error)')
        resumen.append((preg, iguales, total))
        print('\n'.join(lineas[-8:]))
    tot_i = sum(i for _, i, _ in resumen); tot = sum(t for _, _, t in resumen)
    cab = [f'REFERENCIA CON PESOS REALES vs OLLAMA  ({time.strftime("%Y-%m-%d %H:%M")})',
           f'Modelo {MODELO}: Q4_K_M (Q4_K en la mayoria; Q6_K en ffn_down, attn_v y la capa de palabras)',
           f'Total: {tot_i} de {tot} palabras iguales', '']
    with open(os.path.join(AQUI, 'registro_pesos_reales.txt'), 'a', encoding='utf-8') as f:
        f.write('\n'.join(cab + lineas) + '\n' + '=' * 70 + '\n')
    print('\n'.join(cab))


if __name__ == '__main__':
    main()
