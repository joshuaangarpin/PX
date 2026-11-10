"""GENERAR CON LA PX: frases completas de qwen2.5:1.5b con los pesos REALES de Ollama, de principio a fin,
y comparacion en el mismo momento contra Ollama (mismas preguntas, temperatura 0).

Usa la mejor version del bucle (mejora_fusion_qkv_rope: Q+K+V con RoPE pegado, compuerta+subida+SiLU pegadas,
nucleos piezas_k2) pero con 4 cosas nuevas para generar de verdad:
  1. la posicion y la ficha de entrada viven en la tarjeta (est = [ficha, posicion]); el grafo CUDA se graba una vez
     y sirve para todas las palabras;
  2. la entrada se saca de la tabla de fichas real (Q6_K) en la tarjeta;
  3. cos/sin de RoPE se calculan en la tarjeta en float64 para la posicion actual (igual que la referencia);
  4. la atencion mira solo las posiciones 0..pos; al final se elige la palabra (argmax) en la tarjeta.
Tiempo por palabra = reloj de pared: lanzar el grafo + traer la palabra al procesador (como Ollama, que la devuelve).
No cambia ningun archivo existente; solo importa las mejoras.
Uso: GENERAR_PX.bat (detener antes el bucle de noche para tener la tarjeta libre).
"""
import os, sys, time, json, urllib.request, importlib.util
import numpy as np, cupy as cp

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, 'pesos_reales'))
import piezas_k, piezas_k2
from tokenizador import Tokenizador

MODELO = 'qwen2.5:1.5b'
N = int(os.environ.get('N_PALABRAS', '64'))
PREGUNTAS = ['¿Cuál es la capital de Francia?',
             'Explica en una frase qué es una viga de acero.',
             'Write a haiku about winter in Quebec.']
FIN = (151643, 151645)

SRC = r"""
extern "C" __global__ void embed_q6k(const unsigned char* __restrict__ W, const int* __restrict__ est,
                                     float* __restrict__ x, int H){
  int tok = est[0]; size_t fb = (size_t)(H / 256) * 210;
  for (int i = threadIdx.x; i < H; i += blockDim.x){
    const unsigned char* b = W + (size_t)tok * fb + (i >> 8) * 210;
    int w = i & 255, h = w >> 7, r = w & 127, qu = r >> 5, l = r & 31;
    int ql = b[64 * h + l + (qu & 1) * 32], qh = b[128 + 32 * h + l];
    int q = (((ql >> ((qu >= 2) ? 4 : 0)) & 15) | (((qh >> (2 * qu)) & 3) << 4)) - 32;
    float sc = (float)((const signed char*)b)[192 + 8 * h + l / 16 + 2 * qu];
    x[i] = __half2float(*(const __half*)(b + 208)) * sc * (float)q;
  }
}
extern "C" __global__ void rope_tabla(const int* __restrict__ est, const double* __restrict__ inv,
                                      float* __restrict__ cs, float* __restrict__ sn){
  int i = threadIdx.x; double a = (double)est[1] * inv[i];
  cs[i] = (float)cos(a); sn[i] = (float)sin(a);
}
extern "C" __global__ void elegir(const float* __restrict__ lg, int n, int* __restrict__ est){
  __shared__ float bv[1024]; __shared__ int bi[1024];
  float v = -3.4e38f; int k = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x){ float a = lg[i]; if (a > v){ v = a; k = i; } }
  bv[threadIdx.x] = v; bi[threadIdx.x] = k; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1){
    if (threadIdx.x < s){
      float a = bv[threadIdx.x + s]; int j = bi[threadIdx.x + s];
      if (a > bv[threadIdx.x] || (a == bv[threadIdx.x] && j < bi[threadIdx.x])){ bv[threadIdx.x] = a; bi[threadIdx.x] = j; }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0){ est[0] = bi[0]; est[1] += 1; }
}
"""
SRC = '#include <cuda_fp16.h>\n' + SRC


def _cargar(nombre_mod, archivo):
    spec = importlib.util.spec_from_file_location(nombre_mod, os.path.join(AQUI, 'mejoras', archivo))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def ruta_ollama_ok():
    try:
        urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=5).read(); return True
    except Exception:
        return False


def ollama(prompt, n, descargar=False):
    d = {'model': MODELO, 'prompt': prompt, 'raw': True, 'stream': False,
         'options': {'temperature': 0, 'top_k': 1, 'seed': 0, 'num_predict': n}}
    if descargar:
        d['keep_alive'] = 0
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/generate', json.dumps(d).encode(),
                                                      {'Content-Type': 'application/json'}), timeout=600)
    return json.loads(r.read())


class GeneradorPX:
    def __init__(self):
        fq = _cargar('fq_para_generar', 'fusion_qkv_rope.py')
        pz = fq.crear()                                    # pesos reales + referencia v1 + matrices pegadas
        if not hasattr(pz, 'capas'):
            raise SystemExit('No se pudo preparar fusion_qkv_rope (ver resultados/ERRORES.txt).')
        self.pz, self.fq, B = pz, fq, pz._B
        if pz.out.tipo != 'Q6_K':
            raise SystemExit(f'La tabla de fichas es {pz.out.tipo}; este generador solo sabe leer Q6_K.')
        try:
            mem = json.load(open(os.path.join(AQUI, 'resultados', 'memoria.json')))['piezas']['mejora_fusion_qkv_rope']['mejor']
        except Exception:
            mem = {'hilos_fila_chicas': 16, 'hilos_grupo_chicas': 64, 'filas_chicas': 4, 'hilos_fila_bajada_q4': 4,
                   'hilos_fila_gu': 4, 'hilos_grupo_gu': 128, 'filas_gu': 4,
                   'hilos_fila_qkv': 16, 'hilos_grupo_qkv': 64, 'filas_qkv': 4}
        self.cfg = mem
        m = cp.RawModule(code=SRC, options=('-std=c++14',))
        self.k = {n: m.get_function(n) for n in ('embed_q6k', 'rope_tabla', 'elegir')}
        # atencion: misma que piezas.ATT_SRC, pero el largo sale de la tarjeta (est[1] + 1)
        import piezas as P
        att = P.ATT_SRC.replace('float* __restrict__ po, int L, int C, float esc){',
                                'float* __restrict__ po, const int* __restrict__ est, int C, float esc){\n  int L = est[1] + 1;')
        if att == P.ATT_SRC:
            raise SystemExit('No encontre la firma de att1 en piezas.ATT_SRC.')
        a = cp.RawModule(code=att, options=('-std=c++14',))
        self.att1, self.att2 = a.get_function('att1'), a.get_function('att2')
        # nucleo Q+K+V+RoPE con la posicion leida de la tarjeta
        firma = fq._FIRMA_NUEVA.replace('__half* __restrict__ Vc, int pos){',
                                        '__half* __restrict__ Vc, const int* __restrict__ est){\n  int pos = est[1];')
        if firma == fq._FIRMA_NUEVA:
            raise SystemExit('No encontre la firma del nucleo Q+K+V+RoPE.')
        tq, nq = int(mem['hilos_fila_qkv']), int(mem['filas_qkv'])
        src = piezas_k2.SRC.replace(fq._FIN_VIEJO, fq._FIN_NUEVO).replace(fq._FIRMA_VIEJA, firma)
        src = src.replace('void q4k2(', 'void q4k2_rope(').replace('void q6k2(', 'void q6k2_rope(')
        mr = cp.RawModule(code=src.replace('{TPR}', str(tq)).replace('{NR}', str(nq)), options=('-std=c++14',))
        self.rope = {'Q4_K': mr.get_function('q4k2_rope'), 'Q6_K': mr.get_function('q6k2_rope')}
        self.est = cp.zeros(2, cp.int32)
        D = B.D
        self.inv = cp.asarray(float(piezas_k.gguf().meta.get('qwen2.rope.freq_base', 1e6)) ** (-np.arange(0, D, 2, dtype=np.float64) / D))
        self.Lmax = B.L
        self.plan = self._plan()
        cp.cuda.Device().synchronize()
        s = pz.s
        with s:
            self._una(); s.synchronize()                   # compila y calienta
            s.begin_capture(); self._una(); self.grafo = s.end_capture()

    def _plan(self):
        pz, B, fq, mem = self.pz, self.pz._B, self.fq, self.cfg
        K = B._mod(); ops = []
        H, NQ, NKV, D, GQ = B.H, B.NQ, B.NKV, B.D, B.GQ
        x, xn = pz.x, pz.xn
        gemv = pz._gemv_v3(int(mem['hilos_fila_chicas']), int(mem['hilos_grupo_chicas']), int(mem['filas_chicas']), int(mem['hilos_fila_bajada_q4']))
        tg, bg, ng = int(mem['hilos_fila_gu']), int(mem['hilos_grupo_gu']), int(mem['filas_gu'])
        tq, bq_, nq = int(mem['hilos_fila_qkv']), int(mem['hilos_grupo_qkv']), int(mem['filas_qkv'])
        est = self.est                          # el nucleo lee est[1] (posicion); se pasa el arreglo entero

        def gemv_gu(m):
            kn = pz._fg._nucleo_silu(m.tipo, tg, ng)
            grid = ((((m.R + ng - 1) // ng) * tg + bg - 1) // bg,)
            args = (m.W, xn, pz.hh, np.int32(m.R), np.int32(m.nsb))
            return lambda: kn(grid, (bg,), args)

        def gemv_rope(m, off, c):
            kn = self.rope[m.tipo]
            grid = ((((m.R + nq - 1) // nq) * tq + bq_ - 1) // bq_,)
            args = (m.W, xn, pz.qkv, np.int32(m.R), np.int32(m.nsb), np.int32(off), c['bqkv'],
                    pz.cs, pz.sn, pz.qh, c['K'], c['V'], est)
            return lambda: kn(grid, (bq_,), args)

        ops.append(lambda: self.k['embed_q6k']((1,), (256,), (pz.out.W, est, x, np.int32(H))))
        ops.append(lambda: self.k['rope_tabla']((1,), (D // 2,), (est, self.inv, pz.cs, pz.sn)))
        esc, shm = np.float32(1 / np.sqrt(D)), pz.nwp * (GQ * 2 + GQ * D) * 4
        for l, c in enumerate(pz.capas):
            ops.append(lambda c=c, l=l: K['res_norma']((1,), (256,), (x, pz.dd, c['an'], xn, np.int32(H), pz.eps, np.int32(1 if l else 0))))
            ops.append(gemv_rope(c['qkv'], 0, c))
            if c['v_aparte'] is not None:
                ops.append(gemv_rope(c['v_aparte'], fq.NQK, c))
            ops.append(lambda c=c: self.att1((NKV, pz.nt), (32 * pz.nwp,),
                       (pz.qh, c['K'], c['V'], pz.pm, pz.pl, pz.po, est, np.int32(pz.trozo), esc), shared_mem=shm))
            ops.append(lambda: self.att2((NQ,), (D,), (pz.pm, pz.pl, pz.po, pz.ao, np.int32(pz.nt))))
            ops.append(gemv(c['o'], pz.ao, pz.o))
            ops.append(lambda c=c: K['res_norma']((1,), (256,), (x, pz.o, c['fn'], xn, np.int32(H), pz.eps, np.int32(1))))
            if c.get('gu_silu'):
                ops.append(gemv_gu(c['gu']))
            else:
                raise SystemExit('Se esperaba compuerta+subida+SiLU pegadas en todas las capas.')
            ops.append(gemv(c['dn'], pz.hh, pz.dd))
        ops.append(lambda: K['res_norma']((1,), (256,), (x, pz.dd, pz.onorm, xn, np.int32(H), pz.eps, np.int32(1))))
        ops.append(gemv(pz.out, xn, pz.logits))
        ops.append(lambda: self.k['elegir']((1,), (1024,), (pz.logits, np.int32(pz.out.R), est)))
        return ops

    def _una(self):
        for op in self.plan:
            op()

    def generar(self, ids, n):
        s = self.pz.s
        if len(ids) + n > self.Lmax:
            raise ValueError('pregunta + respuesta pasan de 1 024 fichas')
        with s:
            self.est.set(np.array([ids[0], 0], np.int32), stream=s)
            for t in ids[1:]:                              # leer la pregunta (sin cronometro, como el "prompt" de Ollama)
                self.grafo.launch(s)
                self.est[0:1].set(np.array([t], np.int32), stream=s)
            self.grafo.launch(s)                           # la ultima ficha de la pregunta -> primera palabra
            salida = [int(self.est[0:1].get(stream=s)[0])]
            t0 = time.perf_counter()
            while len(salida) < n and salida[-1] not in FIN:
                self.grafo.launch(s)
                salida.append(int(self.est[0:1].get(stream=s)[0]))
            dt = time.perf_counter() - t0
        pasos = max(1, len(salida) - 1)
        return salida, 1000 * dt / pasos, pasos

    def solo_tarjeta(self, rep=50):
        """tiempo de solo la cuenta en la tarjeta (sin traer la palabra), para comparar con el bucle."""
        s = self.pz.s
        with s:
            self.est.set(np.array([9707, 40], np.int32), stream=s)
            e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record(s)
            for _ in range(rep):
                self.est[1:2].set(np.array([40], np.int32), stream=s)
                self.grafo.launch(s)
            e1.record(s); e1.synchronize()
        return cp.cuda.get_elapsed_time(e0, e1) / rep


def main():
    lineas = [f'GENERAR CON LA PX vs OLLAMA  ({time.strftime("%Y-%m-%d %H:%M")})',
              f'{N} palabras por pregunta, temperatura 0, pesos reales Q4_K_M de Ollama, mismo momento', '']
    g = piezas_k.gguf()
    tk = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
    prompts = [f'<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n' for p in PREGUNTAS]

    # 1) Ollama primero (en la tarjeta, como lo usa todo el mundo); al final se descarga para dejar la tarjeta libre
    res_ol = []
    if ruta_ollama_ok():
        ollama('Hola', 4)                                  # calentar
        for i, p in enumerate(prompts):
            r = ollama(p, N, descargar=(i == len(prompts) - 1))
            res_ol.append((r['response'], r['eval_count'], 1000 * r['eval_duration'] / 1e9 / max(1, r['eval_count'])))
        time.sleep(3)
    else:
        lineas.append('Ollama no responde: solo se mide la PX.')

    # 2) la PX
    print('Preparando la PX (pesos reales, referencia, grafo)...', flush=True)
    t0 = time.time(); gen = GeneradorPX(); prep = time.time() - t0
    ms_tarjeta = gen.solo_tarjeta()
    tiempos_px, tiempos_ol, iguales = [], [], 0
    for i, (preg, p) in enumerate(zip(PREGUNTAS, prompts)):
        ids = tk.codificar(p)
        n = res_ol[i][1] if res_ol else N
        out, ms, pasos = gen.generar(ids, n)
        txt = tk.texto(out).replace('<|im_end|>', '').replace('<|endoftext|>', '')
        tiempos_px.append(ms)
        lineas += [f'PREGUNTA: {preg}', f'  PX:     {txt!r}', f'  PX:     {ms:.2f} ms por palabra ({pasos} palabras, reloj de pared)']
        if res_ol:
            txt_ol, n_ol, ms_ol = res_ol[i]
            tiempos_ol.append(ms_ol)
            igual = txt == txt_ol
            iguales += igual
            pref = 0
            while pref < min(len(txt), len(txt_ol)) and txt[pref] == txt_ol[pref]:
                pref += 1
            lineas += [f'  Ollama: {txt_ol!r}', f'  Ollama: {ms_ol:.2f} ms por palabra ({n_ol} palabras)',
                       f'  -> texto {"IGUAL" if igual else f"DIFERENTE desde la letra {pref + 1}"}']
        lineas.append('')
        print('\n'.join(lineas[-7:]), flush=True)
    res = [f'RESUMEN: PX {np.mean(tiempos_px):.2f} ms por palabra (reloj de pared, trayendo cada palabra)',
           f'         PX solo la cuenta en la tarjeta: {ms_tarjeta:.2f} ms',
           f'         preparar la PX (cargar pesos, referencia, grafo): {prep:.0f} s']
    if tiempos_ol:
        res += [f'         Ollama {np.mean(tiempos_ol):.2f} ms por palabra (su propio cronometro, eval_duration)',
                f'         textos iguales: {iguales} de {len(PREGUNTAS)}',
                f'         PX {"MAS RAPIDA" if np.mean(tiempos_px) < np.mean(tiempos_ol) else "MAS LENTA"} '
                f'({100 * (np.mean(tiempos_px) / np.mean(tiempos_ol) - 1):+.1f} %)']
    lineas += res
    with open(os.path.join(AQUI, 'registro_generar_px.txt'), 'a', encoding='utf-8') as f:
        f.write('\n'.join(lineas) + '\n' + '=' * 70 + '\n')
    print('\n'.join(res))


if __name__ == '__main__':
    main()
