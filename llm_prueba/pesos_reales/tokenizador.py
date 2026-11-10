# -*- coding: utf-8 -*-
r"""Tokenizador de qwen2 (BPE de bytes, como GPT-2) hecho con la biblioteca estandar.

Usa el vocabulario y las uniones ("merges") que vienen DENTRO del archivo GGUF,
asi no hay que bajar nada. El pre-corte imita la expresion de qwen2:
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
"""

ESPECIALES = ('<|im_start|>', '<|im_end|>', '<|endoftext|>')


def _letra(c): return c.isalpha()
def _num(c): return c.isnumeric()
def _esp(c): return c.isspace()
def _punt(c): return not (_esp(c) or _letra(c) or _num(c))


def precortar(s):
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        # 1. contracciones
        if c == "'":
            t = next((t for t in ('s', 't', 're', 've', 'm', 'll', 'd')
                      if s[i + 1:i + 1 + len(t)].lower() == t), None)
            if t:
                out.append(s[i:i + 1 + len(t)]); i += 1 + len(t); continue
        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        j = i
        if c not in '\r\n' and not _letra(c) and not _num(c) and i + 1 < n and _letra(s[i + 1]):
            j = i + 1
        if _letra(s[j]):
            k = j
            while k < n and _letra(s[k]): k += 1
            out.append(s[i:k]); i = k; continue
        # 3. un digito
        if _num(c):
            out.append(c); i += 1; continue
        # 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        j = i + 1 if (c == ' ' and i + 1 < n and _punt(s[i + 1])) else i
        if j < n and _punt(s[j]):
            k = j
            while k < n and _punt(s[k]): k += 1
            while k < n and s[k] in '\r\n': k += 1
            out.append(s[i:k]); i = k; continue
        # 5-7. espacios
        k = i
        while k < n and _esp(s[k]): k += 1
        ult = max((p for p in range(i, k) if s[p] in '\r\n'), default=-1)
        if ult >= 0:                                       # \s*[\r\n]+
            out.append(s[i:ult + 1]); i = ult + 1; continue
        if k < n and k - i > 1:                            # \s+(?!\S): deja el ultimo espacio para la palabra
            out.append(s[i:k - 1]); i = k - 1; continue
        out.append(s[i:k]); i = k                          # \s+
    return out


def _bytes_a_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class Tokenizador:
    def __init__(self, tokens, merges):
        self.tokens = list(tokens)
        self.id = {t: i for i, t in enumerate(self.tokens)}
        self.rango = {tuple(m.split(' ', 1)): r for r, m in enumerate(merges)}
        self.b2u = _bytes_a_unicode()
        self.u2b = {u: b for b, u in self.b2u.items()}
        self.memo = {}

    def _bpe(self, palabra):
        if palabra in self.memo:
            return self.memo[palabra]
        partes = list(palabra)
        while len(partes) > 1:
            pares = [(self.rango.get((a, b), 1 << 30), k) for k, (a, b) in enumerate(zip(partes, partes[1:]))]
            r, k = min(pares)
            if r == 1 << 30:
                break
            partes[k:k + 2] = [partes[k] + partes[k + 1]]
        ids = [self.id[p] for p in partes]
        self.memo[palabra] = ids
        return ids

    def codificar(self, texto):
        ids, i = [], 0
        while i < len(texto):
            prox = [(texto.find(e, i), e) for e in ESPECIALES]
            prox = [(p, e) for p, e in prox if p >= 0]
            fin, esp = min(prox) if prox else (len(texto), None)
            for trozo in precortar(texto[i:fin]):
                ids += self._bpe(''.join(self.b2u[b] for b in trozo.encode('utf-8')))
            if esp is None:
                break
            ids.append(self.id[esp]); i = fin + len(esp)
        return ids

    def texto(self, ids):
        out = bytearray()
        for i in ids:
            t = self.tokens[i]
            out += t.encode() if t in ESPECIALES else bytes(self.u2b.get(ch, 63) for ch in t)
        return out.decode('utf-8', 'replace')
