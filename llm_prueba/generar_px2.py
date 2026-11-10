"""GENERAR CON LA PX, version 2: atencion con MAS PRECISION (regla de Josh: siempre ganar precision).

Cambio contra generar_px.py (que no se toca): la pregunta Q y la memoria K/V de la atencion se guardan en
float32 (antes en media precision, half) y la atencion usa expf exacta (antes __expf rapida).
Todo lo demas igual: mismos pesos reales Q4_K/Q6_K, mismas matrices pegadas, mismo grafo.
Costo esperado: la memoria K/V ocupa y se lee el doble (con frases cortas casi no se nota).

La prueba corre, en el mismo momento: Ollama, la PX v1 (half) y la PX v2 (float32), y compara textos y tiempos.
Uso: GENERAR_PX2.bat (con el bucle de noche detenido).
"""
import os, sys, gc, time
import numpy as np, cupy as cp

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import generar_px as G
import piezas_k, piezas_k2
from tokenizador import Tokenizador

ATT32 = r"""
#define GQ 6
#define D 128
#define NKV 2
extern "C" __global__ void att1f(const float* __restrict__ q, const float* __restrict__ K, const float* __restrict__ V,
                                 float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po,
                                 const int* __restrict__ est, int C, float esc){
  int L = est[1] + 1;
  int kv = blockIdx.x, trozo = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  float qv[GQ][4], m[GQ], l[GQ], o[GQ][4];
  #pragma unroll
  for (int g = 0; g < GQ; g++){ m[g] = -1e30f; l[g] = 0.f;
    #pragma unroll
    for (int d = 0; d < 4; d++){ qv[g][d] = q[(kv*GQ + g)*D + lane*4 + d] * esc; o[g][d] = 0.f; } }
  int ini = trozo * C, fin = min(L, ini + C);
  for (int p = ini + w; p < fin; p += nw){
    float4 k4 = *(const float4*)(K + ((size_t)p*NKV + kv)*D + lane*4), v4 = *(const float4*)(V + ((size_t)p*NKV + kv)*D + lane*4);
    #pragma unroll
    for (int g = 0; g < GQ; g++){
      float s = qv[g][0]*k4.x + qv[g][1]*k4.y + qv[g][2]*k4.z + qv[g][3]*k4.w;
      for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
      float mn = fmaxf(m[g], s), a = expf(m[g] - mn), b = expf(s - mn);
      l[g] = l[g]*a + b; o[g][0] = o[g][0]*a + b*v4.x; o[g][1] = o[g][1]*a + b*v4.y; o[g][2] = o[g][2]*a + b*v4.z; o[g][3] = o[g][3]*a + b*v4.w; m[g] = mn; } }
  extern __shared__ float sh[];
  float* yo = sh + w*(GQ*2 + GQ*D);
  #pragma unroll
  for (int g = 0; g < GQ; g++){ if (lane == 0){ yo[g] = m[g]; yo[GQ + g] = l[g]; }
    #pragma unroll
    for (int d = 0; d < 4; d++) yo[2*GQ + g*D + lane*4 + d] = o[g][d]; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < GQ*D; idx += blockDim.x){
    int g = idx / D, d = idx % D; float M = -1e30f;
    for (int ww = 0; ww < nw; ww++) M = fmaxf(M, sh[ww*(GQ*2 + GQ*D) + g]);
    float LL = 0.f, OO = 0.f;
    for (int ww = 0; ww < nw; ww++){ float* s2 = sh + ww*(GQ*2 + GQ*D); float a = expf(s2[g] - M); LL += s2[GQ + g]*a; OO += s2[2*GQ + g*D + d]*a; }
    size_t base = ((size_t)trozo*NKV*GQ + kv*GQ + g);
    po[base*D + d] = OO; if (d == 0){ pm[base] = M; pl[base] = LL; } }
}
extern "C" __global__ void att2f(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                                 float* __restrict__ out, int ntrozos){
  int hq = blockIdx.x, d = threadIdx.x; float M = -1e30f;
  for (int t = 0; t < ntrozos; t++) M = fmaxf(M, pm[(size_t)t*NKV*GQ + hq]);
  float LL = 0.f, OO = 0.f;
  for (int t = 0; t < ntrozos; t++){ size_t b = (size_t)t*NKV*GQ + hq; float a = expf(pm[b] - M); LL += pl[b]*a; OO += po[b*D + d]*a; }
  out[hq*D + d] = OO / LL;
}
"""


class GeneradorPX32(G.GeneradorPX):
    """igual que GeneradorPX, pero Q y la memoria K/V en float32 y exponenciales exactas."""

    def _plan(self):
        pz, B, fq, mem = self.pz, self.pz._B, self.fq, self.cfg
        H, NQ, NKV, D, GQ, L = B.H, B.NQ, B.NKV, B.D, B.GQ, B.L
        # nucleo Q+K+V+RoPE que escribe Q y K/V en float32 (misma cuenta, sin redondear a half)
        firma = fq._FIRMA_NUEVA.replace('__half* __restrict__ Vc, int pos){',
                                        '__half* __restrict__ Vc, const int* __restrict__ est){\n  int pos = est[1];')
        firma = firma.replace('__half* __restrict__ qsal', 'float* __restrict__ qsal') \
                     .replace('__half* __restrict__ Kc, __half* __restrict__ Vc', 'float* __restrict__ Kc, float* __restrict__ Vc')
        fin = fq._FIN_NUEVO.replace('__float2half(', '(')
        if 'float* __restrict__ qsal' not in firma or 'float* __restrict__ Kc' not in firma or '__float2half' in fin:
            raise SystemExit('No pude preparar el nucleo Q+K+V en float32 (cambio la firma en fusion_qkv_rope).')
        tq, nq = int(mem['hilos_fila_qkv']), int(mem['filas_qkv'])
        src = piezas_k2.SRC.replace(fq._FIN_VIEJO, fin).replace(fq._FIRMA_VIEJA, firma)
        src = src.replace('void q4k2(', 'void q4k2_rope32(').replace('void q6k2(', 'void q6k2_rope32(')
        mr = cp.RawModule(code=src.replace('{TPR}', str(tq)).replace('{NR}', str(nq)), options=('-std=c++14',))
        self.rope = {'Q4_K': mr.get_function('q4k2_rope32'), 'Q6_K': mr.get_function('q6k2_rope32')}
        ma = cp.RawModule(code=ATT32, options=('-std=c++14',))
        self.att1, self.att2 = ma.get_function('att1f'), ma.get_function('att2f')
        # memoria nueva en float32 (las de half del bucle quedan sin usar)
        self.qf = cp.zeros(NQ * D, cp.float32)
        for c in pz.capas:
            c['K32'] = cp.zeros((L, NKV, D), cp.float32)
            c['V32'] = cp.zeros((L, NKV, D), cp.float32)

        K = B._mod(); ops = []
        x, xn = pz.x, pz.xn
        gemv = pz._gemv_v3(int(mem['hilos_fila_chicas']), int(mem['hilos_grupo_chicas']), int(mem['filas_chicas']), int(mem['hilos_fila_bajada_q4']))
        tg, bg, ng = int(mem['hilos_fila_gu']), int(mem['hilos_grupo_gu']), int(mem['filas_gu'])
        bq_ = int(mem['hilos_grupo_qkv'])
        est = self.est

        def gemv_gu(m):
            kn = pz._fg._nucleo_silu(m.tipo, tg, ng)
            grid = ((((m.R + ng - 1) // ng) * tg + bg - 1) // bg,)
            args = (m.W, xn, pz.hh, np.int32(m.R), np.int32(m.nsb))
            return lambda: kn(grid, (bg,), args)

        def gemv_rope(m, off, c):
            kn = self.rope[m.tipo]
            grid = ((((m.R + nq - 1) // nq) * tq + bq_ - 1) // bq_,)
            args = (m.W, xn, pz.qkv, np.int32(m.R), np.int32(m.nsb), np.int32(off), c['bqkv'],
                    pz.cs, pz.sn, self.qf, c['K32'], c['V32'], est)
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
                       (self.qf, c['K32'], c['V32'], pz.pm, pz.pl, pz.po, est, np.int32(pz.trozo), esc), shared_mem=shm))
            ops.append(lambda: self.att2((NQ,), (D,), (pz.pm, pz.pl, pz.po, pz.ao, np.int32(pz.nt))))
            ops.append(gemv(c['o'], pz.ao, pz.o))
            ops.append(lambda c=c: K['res_norma']((1,), (256,), (x, pz.o, c['fn'], xn, np.int32(H), pz.eps, np.int32(1))))
            if not c.get('gu_silu'):
                raise SystemExit('Se esperaba compuerta+subida+SiLU pegadas en todas las capas.')
            ops.append(gemv_gu(c['gu']))
            ops.append(gemv(c['dn'], pz.hh, pz.dd))
        ops.append(lambda: K['res_norma']((1,), (256,), (x, pz.dd, pz.onorm, xn, np.int32(H), pz.eps, np.int32(1))))
        ops.append(gemv(pz.out, xn, pz.logits))
        ops.append(lambda: self.k['elegir']((1,), (1024,), (pz.logits, np.int32(pz.out.R), est)))
        return ops


def correr(clase, nombre, tk, prompts, ns):
    gen = clase()
    ms_tarjeta = gen.solo_tarjeta()
    res = []
    for p, n in zip(prompts, ns):
        out, ms, pasos = gen.generar(tk.codificar(p), n)
        res.append((tk.texto(out).replace('<|im_end|>', '').replace('<|endoftext|>', ''), ms, pasos))
    del gen; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); cp.cuda.Device().synchronize()
    return nombre, res, ms_tarjeta


def main():
    g = piezas_k.gguf()
    tk = Tokenizador(g.meta['tokenizer.ggml.tokens'], g.meta['tokenizer.ggml.merges'])
    prompts = [f'<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n' for p in G.PREGUNTAS]
    lineas = [f'GENERAR PX v1 (half) y v2 (float32) vs OLLAMA  ({time.strftime("%Y-%m-%d %H:%M")})',
              f'hasta {G.N} palabras por pregunta, temperatura 0, pesos reales, mismo momento', '']
    ol = []
    if G.ruta_ollama_ok():
        G.ollama('Hola', 4)
        for i, p in enumerate(prompts):
            r = G.ollama(p, G.N, descargar=(i == len(prompts) - 1))
            ol.append((r['response'], 1000 * r['eval_duration'] / 1e9 / max(1, r['eval_count']), r['eval_count']))
        time.sleep(3)
    ns = [o[2] for o in ol] if ol else [G.N] * len(prompts)
    corridas = [correr(G.GeneradorPX, 'PX v1 (half)', tk, prompts, ns),
                correr(GeneradorPX32, 'PX v2 (float32)', tk, prompts, ns)]
    for i, preg in enumerate(G.PREGUNTAS):
        lineas.append(f'PREGUNTA: {preg}')
        if ol:
            lineas.append(f'  Ollama           {ol[i][1]:5.2f} ms  {ol[i][0]!r}')
        for nombre, res, _ in corridas:
            txt, ms, pasos = res[i]
            marca = ('IGUAL a Ollama' if txt == ol[i][0] else 'DIFERENTE') if ol else ''
            lineas.append(f'  {nombre:16s} {ms:5.2f} ms  {txt!r}  -> {marca}')
        lineas.append('')
    lineas.append('RESUMEN (ms por palabra, reloj de pared):')
    if ol:
        lineas.append(f'  Ollama           {np.mean([o[1] for o in ol]):.2f} ms')
    for nombre, res, mt in corridas:
        iguales = sum(res[i][0] == ol[i][0] for i in range(len(res))) if ol else 0
        lineas.append(f'  {nombre:16s} {np.mean([r[1] for r in res]):.2f} ms  (solo tarjeta {mt:.2f} ms)  textos iguales a Ollama: {iguales} de {len(res)}')
    with open(os.path.join(AQUI, 'registro_generar_px.txt'), 'a', encoding='utf-8') as f:
        f.write('\n'.join(lineas) + '\n' + '=' * 70 + '\n')
    print('\n'.join(lineas))


if __name__ == '__main__':
    main()
