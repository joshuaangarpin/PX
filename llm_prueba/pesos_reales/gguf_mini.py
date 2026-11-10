# -*- coding: utf-8 -*-
"""Lector GGUF minimo (solo biblioteca estandar + numpy), sin dependencias nuevas.

Lee la cabecera (metadatos y lista de tensores) y descuantiza los tipos que usa
qwen2.5:1.5b de Ollama: F32, F16, Q4_K, Q6_K, Q8_0, Q4_0. Formatos segun ggml
(ggml-common.h): las cuentas son las mismas de llama.cpp, en float32.
No modifica el archivo: lo abre en solo lectura con memmap.
"""
import struct
import numpy as np

TIPOS = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0',
         10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}
# (pesos por bloque, bytes por bloque)
BLOQUE = {'F32': (1, 4), 'F16': (1, 2), 'Q4_0': (32, 18), 'Q8_0': (32, 34),
          'Q4_K': (256, 144), 'Q6_K': (256, 210), 'BF16': (1, 2)}


class GGUF:
    def __init__(self, ruta):
        self.ruta = ruta
        self.mm = np.memmap(ruta, dtype=np.uint8, mode='r')
        self.p = 0
        if bytes(self.mm[:4]) != b'GGUF':
            raise ValueError(f'{ruta} no es un archivo GGUF')
        self.p = 4
        self.version = self._u32()
        nt, nk = self._u64(), self._u64()
        self.meta = {}
        for _ in range(nk):
            k = self._str()
            self.meta[k] = self._valor(self._u32())
        self.tensores = {}
        for _ in range(nt):
            nombre = self._str()
            nd = self._u32()
            forma = [self._u64() for _ in range(nd)]
            tipo = TIPOS.get(self._u32(), '?')
            off = self._u64()
            self.tensores[nombre] = (tipo, forma, off)
        alin = self.meta.get('general.alignment', 32)
        self.base = (self.p + alin - 1) // alin * alin

    # --- lectura de la cabecera ---
    def _lee(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack('<' + fmt, bytes(self.mm[self.p:self.p + n]))[0]
        self.p += n
        return v

    def _u32(self): return self._lee('I')
    def _u64(self): return self._lee('Q')

    def _str(self):
        n = self._u64()
        s = bytes(self.mm[self.p:self.p + n]).decode('utf-8', 'replace')
        self.p += n
        return s

    def _valor(self, t):
        f = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        if t in f:
            return self._lee(f[t])
        if t == 8:
            return self._str()
        if t == 9:
            st, n = self._u32(), self._u64()
            if st in f:  # arreglo numerico: leerlo de una vez
                dt = np.dtype('<' + f[st])
                a = np.frombuffer(bytes(self.mm[self.p:self.p + n * dt.itemsize]), dtype=dt)
                self.p += n * dt.itemsize
                return a
            return [self._valor(st) for _ in range(n)]
        raise ValueError(f'tipo de metadato desconocido {t}')

    # --- tensores ---
    def crudo(self, nombre):
        tipo, forma, off = self.tensores[nombre]
        n = int(np.prod(forma))
        pb, bb = BLOQUE[tipo]
        ini = self.base + off
        return tipo, forma, self.mm[ini:ini + n // pb * bb]

    def tensor(self, nombre, dtype=np.float32):
        """Devuelve el tensor descuantizado con forma (filas, columnas) como en PyTorch."""
        tipo, forma, b = self.crudo(nombre)
        n = int(np.prod(forma))
        if tipo == 'F32':
            w = b.view(np.float32).astype(np.float32)
        elif tipo == 'F16':
            w = b.view(np.float16).astype(np.float32)
        elif tipo == 'Q8_0':
            w = deq_q8_0(b)
        elif tipo == 'Q4_0':
            w = deq_q4_0(b)
        elif tipo == 'Q4_K':
            w = deq_q4_k(b)
        elif tipo == 'Q6_K':
            w = deq_q6_k(b)
        else:
            raise NotImplementedError(f'{nombre}: tipo {tipo} sin descuantizar todavia')
        w = w[:n].reshape(list(reversed(forma)))  # GGUF guarda la forma al reves (ne0 = columnas)
        return w.astype(dtype, copy=False)


def deq_q8_0(b):
    blk = np.asarray(b).reshape(-1, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    q = blk[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)


def deq_q4_0(b):
    blk = np.asarray(b).reshape(-1, 18)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blk[:, 2:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.float32) - 8
    return (d * q).reshape(-1)


def _escalas_k(sc):
    """get_scale_min_k4 de ggml: 12 bytes -> 8 escalas y 8 minimos de 6 bits."""
    sc = sc.astype(np.uint8)
    s = np.empty((sc.shape[0], 8), np.uint8)
    m = np.empty((sc.shape[0], 8), np.uint8)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s.astype(np.float32), m.astype(np.float32)


def deq_q4_k(b):
    blk = np.asarray(b).reshape(-1, 144)
    d = blk[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = blk[:, 2:4].copy().view(np.float16).astype(np.float32)
    s, m = _escalas_k(blk[:, 4:16])
    qs = blk[:, 16:144].reshape(-1, 4, 32)            # 4 trozos de 32 bytes = 64 pesos cada uno
    out = np.empty((blk.shape[0], 8, 32), np.float32)
    for j in range(4):
        out[:, 2 * j] = (qs[:, j] & 0x0F)
        out[:, 2 * j + 1] = (qs[:, j] >> 4)
    out = d[:, :, None] * s[:, :, None] * out - dmin[:, :, None] * m[:, :, None]
    return out.reshape(-1)


def deq_q6_k(b):
    blk = np.asarray(b).reshape(-1, 210)
    ql = blk[:, 0:128].astype(np.int32)
    qh = blk[:, 128:192].astype(np.int32)
    sc = blk[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = blk[:, 208:210].copy().view(np.float16).astype(np.float32)
    out = np.empty((blk.shape[0], 256), np.float32)
    for mitad in range(2):                              # dos mitades de 128 pesos
        l = ql[:, 64 * mitad:64 * mitad + 64]
        h = qh[:, 32 * mitad:32 * mitad + 32]
        s = sc[:, 8 * mitad:8 * mitad + 8]
        q1 = ((l[:, :32] & 0xF) | (((h >> 0) & 3) << 4)) - 32
        q2 = ((l[:, 32:] & 0xF) | (((h >> 2) & 3) << 4)) - 32
        q3 = ((l[:, :32] >> 4) | (((h >> 4) & 3) << 4)) - 32
        q4 = ((l[:, 32:] >> 4) | (((h >> 6) & 3) << 4)) - 32
        i = np.arange(32) // 16                         # escala cada 16 pesos
        base = 128 * mitad
        out[:, base + 0:base + 32] = d * s[:, 0 + i] * q1
        out[:, base + 32:base + 64] = d * s[:, 2 + i] * q2
        out[:, base + 64:base + 96] = d * s[:, 4 + i] * q3
        out[:, base + 96:base + 128] = d * s[:, 6 + i] * q4
    return out.reshape(-1)


if __name__ == '__main__':
    import sys, collections
    g = GGUF(sys.argv[1])
    for k, v in g.meta.items():
        if k.startswith('tokenizer.ggml.') and isinstance(v, (list, np.ndarray)):
            print(k, f'= [{len(v)} elementos]')
        else:
            print(k, '=', str(v)[:120])
    c = collections.Counter(t for t, _, _ in g.tensores.values())
    for n, (t, f, _) in g.tensores.items():
        if 'blk.' not in n or n.startswith(('blk.0.', 'blk.1.')):
            print(f'{n:32s} {t:5s} {f}')
    print(dict(c))
