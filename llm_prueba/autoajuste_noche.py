"""AUTOAJUSTE DE NOCHE (PX, 8 nov 2026): N pruebas (por defecto 1000) que aprenden de las anteriores.
Piezas de Qwen2.5-1.5B al generar una palabra, todas en la tarjeta y medidas de forma honesta (pesos distintos que se turnan):
  1) MLP con pesos de 4 bits (la que ya le gana a Ollama en lectura de memoria).
  2) ATENCION con la memoria de la conversacion (KV cache) de 1 024 y de 4 096 palabras, 12 cabezas, 2 grupos de KV, dimension 128.
Como aprende ("derivada medida"):
  fase A: prueba cada combinacion una vez;
  fase B: repite las mejores 5 veces y se queda con la mediana (el ruido de la tarjeta no engana);
  fase C: desde la mejor, cambia UN ajuste un paso hacia cada lado; si mejora, avanza hacia ahi; si no, prueba otro ajuste.
Cada prueba se comprueba contra la cuenta normal: si da distinto, no cuenta (precision primero).
Guarda: autoajuste_pruebas.csv (cada prueba con su tiempo), autoajuste_resumen.txt (lo que Claude necesita para mejorar la PX)."""
import sys, time, itertools, json, numpy as np, cupy as cp
N_PRUEBAS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
T0 = time.perf_counter()
dev = cp.cuda.runtime.getDeviceProperties(0); TARJETA = dev['name'].decode()
rs = cp.random.RandomState(7)
# ------------------------------------------------------------------ pieza 1: MLP de 4 bits
H, I, G, NB, EPS = 1536, 8960, 32, 8, 1e-6
gam = (1 + 0.1 * rs.standard_normal(H, dtype=cp.float32)).astype(cp.float16)
x = rs.standard_normal(H, dtype=cp.float32).astype(cp.float16)
def comprimir(W):
    r, c = W.shape; Wg_ = W.reshape(r, c // G, G)
    s = cp.maximum(cp.abs(Wg_).max(axis=2) / 7.0, 1e-12).astype(cp.float16)
    q = cp.clip(cp.rint(Wg_ / s.astype(cp.float32)[..., None]) + 8, 0, 15).astype(cp.uint8).reshape(r, c)
    paq = cp.ascontiguousarray((q[:, 0::2] | (q[:, 1::2] << 4)).astype(cp.uint8))
    deq = ((q.astype(cp.float32) - 8).reshape(r, c // G, G) * s.astype(cp.float32)[..., None]).reshape(r, c)
    return paq, cp.ascontiguousarray(s), deq
MLP_COPIAS, MLP_REF = [], None
for b in range(NB):
    Qg, Sg, Dg = comprimir(rs.standard_normal((I, H), dtype=cp.float32) * 0.02)
    Qu, Su, Du = comprimir(rs.standard_normal((I, H), dtype=cp.float32) * 0.02)
    Qd, Sd, Dd = comprimir(rs.standard_normal((H, I), dtype=cp.float32) * 0.02)
    MLP_COPIAS.append((Qg, Sg, Qu, Su, Qd, Sd))
    if b == 0:
        xf = x.astype(cp.float32)
        xn = ((xf * (1.0 / cp.sqrt(cp.mean(xf * xf) + EPS))).astype(cp.float16) * gam).astype(cp.float32)
        g = (Dg @ xn).astype(cp.float16).astype(cp.float32); u = (Du @ xn).astype(cp.float16).astype(cp.float32)
        hh = (g / (1 + cp.exp(-g)) * u).astype(cp.float16).astype(cp.float32)
        MLP_REF = (Dd @ hh).astype(cp.float16).astype(cp.float32) + xf
    del Dg, Du, Dd
MLP_BYTES = sum(a.nbytes for a in MLP_COPIAS[0])
MLP_SRC = r'''
#include <cuda_fp16.h>
#define TPR {TPR}
#define NW {NW}
__device__ __forceinline__ float p8(unsigned w, float e, float4 a, float4 b){
  return e * ((float)((int)( w        & 15u) - 8) * a.x + (float)((int)((w >> 4)  & 15u) - 8) * a.y
            + (float)((int)((w >> 8)  & 15u) - 8) * a.z + (float)((int)((w >> 12) & 15u) - 8) * a.w
            + (float)((int)((w >> 16) & 15u) - 8) * b.x + (float)((int)((w >> 20) & 15u) - 8) * b.y
            + (float)((int)((w >> 24) & 15u) - 8) * b.z + (float)((int)( w >> 28       ) - 8) * b.w); }
__device__ __forceinline__ void carga(const unsigned* q, int c, unsigned* w){
#if NW == 1
  w[0] = q[c];
#elif NW == 2
  uint2 v = ((const uint2*)q)[c]; w[0] = v.x; w[1] = v.y;
#else
  uint4 v = ((const uint4*)q)[c]; w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
#endif
}
__device__ __forceinline__ float suma(float v){
  #pragma unroll
  for (int o = TPR/2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o, TPR); return v; }
extern "C" __global__ void norma(const __half* __restrict__ x, const __half* __restrict__ gam, float* __restrict__ xn, int H, float eps){
  __shared__ float red[32]; float s = 0.f;
  for (int k = threadIdx.x; k < H; k += blockDim.x){ float v = __half2float(x[k]); s += v*v; }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32){ float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o); if (threadIdx.x == 0) red[0] = rsqrtf(t / H + eps); }
  __syncthreads(); float r = red[0];
  for (int k = threadIdx.x; k < H; k += blockDim.x)
    xn[k] = __half2float(__float2half(__half2float(__float2half(__half2float(x[k]) * r)) * __half2float(gam[k])));
}
extern "C" __global__ void k1q(const __half* __restrict__ x, const __half* __restrict__ gam, const float* __restrict__ xng,
    const unsigned* __restrict__ Qg, const __half* __restrict__ Sg, const unsigned* __restrict__ Qu, const __half* __restrict__ Su,
    __half* __restrict__ h, int H, int I, float eps, int norma_aparte){
  extern __shared__ float4 xn4[]; float* xn = (float*)xn4; __shared__ float red[32];
  if (norma_aparte){ for (int k = threadIdx.x; k < H; k += blockDim.x) xn[k] = xng[k]; }
  else {
    float s = 0.f;
    for (int k = threadIdx.x; k < H; k += blockDim.x){ float v = __half2float(x[k]); s += v*v; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32){ float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
      for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o); if (threadIdx.x == 0) red[0] = rsqrtf(t / H + eps); }
    __syncthreads(); float r = red[0];
    for (int k = threadIdx.x; k < H; k += blockDim.x)
      xn[k] = __half2float(__float2half(__half2float(__float2half(__half2float(x[k]) * r)) * __half2float(gam[k])));
  }
  __syncthreads();
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= I) return;
  int nw = H / 8, nc = nw / NW; float ag = 0.f, au = 0.f;
  const unsigned* qg = Qg + (size_t)fila*nw; const unsigned* qu = Qu + (size_t)fila*nw;
  const __half* sg = Sg + (size_t)fila*(H/32); const __half* su = Su + (size_t)fila*(H/32);
  #pragma unroll {UNR}
  for (int c = l; c < nc; c += TPR){
    unsigned wg[NW], wu[NW]; carga(qg, c, wg); carga(qu, c, wu);
    #pragma unroll
    for (int k = 0; k < NW; k++){ int wi = c*NW + k; float4 a = xn4[2*wi], b = xn4[2*wi+1];
      ag += p8(wg[k], __half2float(sg[wi >> 2]), a, b); au += p8(wu[k], __half2float(su[wi >> 2]), a, b); } }
  ag = suma(ag); au = suma(au);
  if (l == 0){ float g2 = __half2float(__float2half(ag)), u2 = __half2float(__float2half(au)); h[fila] = __float2half(g2 / (1.f + __expf(-g2)) * u2); }
}
extern "C" __global__ void k2q(const unsigned* __restrict__ Qd, const __half* __restrict__ Sd, const __half* __restrict__ h,
                               const __half* __restrict__ x, float* __restrict__ y, int H, int I){
  int fila = (blockIdx.x * blockDim.x + threadIdx.x) / TPR, l = threadIdx.x % TPR;
  if (fila >= H) return;
  int nw = I / 8, nc = nw / NW; float a = 0.f;
  const unsigned* q = Qd + (size_t)fila*nw; const __half* sd = Sd + (size_t)fila*(I/32); const uint4* h8 = (const uint4*)h;
  #pragma unroll {UNR}
  for (int c = l; c < nc; c += TPR){
    unsigned w[NW]; carga(q, c, w);
    #pragma unroll
    for (int k = 0; k < NW; k++){ int wi = c*NW + k; uint4 v = h8[wi]; const __half2* p = (const __half2*)&v;
      float2 f0 = __half22float2(p[0]), f1 = __half22float2(p[1]), f2 = __half22float2(p[2]), f3 = __half22float2(p[3]);
      a += p8(w[k], __half2float(sd[wi >> 2]), make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y)); } }
  a = suma(a);
  if (l == 0) y[fila] = __half2float(__float2half(a)) + __half2float(x[fila]);
}'''
MLP_EJES = {'hilos_fila': [4, 8, 16, 32], 'bytes_hilo': [4, 8, 16], 'hilos_grupo': [64, 128, 256, 512], 'desenrollar': [1, 2, 4], 'norma_aparte': [0, 1]}
hbuf = cp.empty(I, cp.float16); ybuf = cp.empty(H, cp.float32); xng = cp.empty(H, cp.float32)
# ------------------------------------------------------------------ pieza 2: atencion con KV cache
NQ, NKV, D = 12, 2, 128; GQ = NQ // NKV
def kv_datos(L):
    copias = [(rs.standard_normal((L, NKV, D), dtype=cp.float32).astype(cp.float16),
               rs.standard_normal((L, NKV, D), dtype=cp.float32).astype(cp.float16)) for _ in range(28)]   # 28 capas con su propia memoria: la cache L2 no alcanza a guardarla
    q = rs.standard_normal((NQ, D), dtype=cp.float32).astype(cp.float16)
    K, V = copias[0]; Kf, Vf, qf = K.astype(cp.float32), V.astype(cp.float32), q.astype(cp.float32)
    ref = cp.empty((NQ, D), cp.float32)
    for hq in range(NQ):
        kv = hq // GQ; s = (Kf[:, kv, :] @ qf[hq]) / np.sqrt(D); p = cp.exp(s - s.max()); p /= p.sum(); ref[hq] = p @ Vf[:, kv, :]
    return {'L': L, 'copias': copias, 'q': q, 'ref': ref, 'bytes': copias[0][0].nbytes * 2}
KV = {1024: kv_datos(1024), 4096: kv_datos(4096)}
ATT_SRC = r'''
#include <cuda_fp16.h>
#define GQ 6
#define D 128
#define NKV 2
// bloque = (grupo KV, trozo de la conversacion); un warp por palabra a la vez; cada hilo lleva 4 dimensiones.
// K y V se leen UNA vez para las 6 cabezas que comparten grupo (ahorro de la forma PX: todo dentro, sin volver).
extern "C" __global__ void att1(const __half* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                                float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po, int L, int C, float esc){
  int kv = blockIdx.x, trozo = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  float qv[GQ][4], m[GQ], l[GQ], o[GQ][4];
  #pragma unroll
  for (int g = 0; g < GQ; g++){ m[g] = -1e30f; l[g] = 0.f;
    #pragma unroll
    for (int d = 0; d < 4; d++){ qv[g][d] = __half2float(q[(kv*GQ + g)*D + lane*4 + d]) * esc; o[g][d] = 0.f; } }
  int ini = trozo * C, fin = min(L, ini + C);
  for (int p = ini + w; p < fin; p += nw){
    uint2 kk = *(const uint2*)(K + ((size_t)p*NKV + kv)*D + lane*4), vv = *(const uint2*)(V + ((size_t)p*NKV + kv)*D + lane*4);
    float2 k0 = __half22float2(*(__half2*)&kk.x), k1 = __half22float2(*(__half2*)&kk.y);
    float2 v0 = __half22float2(*(__half2*)&vv.x), v1 = __half22float2(*(__half2*)&vv.y);
    #pragma unroll
    for (int g = 0; g < GQ; g++){
      float s = qv[g][0]*k0.x + qv[g][1]*k0.y + qv[g][2]*k1.x + qv[g][3]*k1.y;
      for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
      float mn = fmaxf(m[g], s), a = __expf(m[g] - mn), b = __expf(s - mn);
      l[g] = l[g]*a + b; o[g][0] = o[g][0]*a + b*v0.x; o[g][1] = o[g][1]*a + b*v0.y; o[g][2] = o[g][2]*a + b*v1.x; o[g][3] = o[g][3]*a + b*v1.y; m[g] = mn; } }
  extern __shared__ float sh[];           // por warp: m[GQ], l[GQ], o[GQ][D]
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
    for (int ww = 0; ww < nw; ww++){ float* s2 = sh + ww*(GQ*2 + GQ*D); float a = __expf(s2[g] - M); LL += s2[GQ + g]*a; OO += s2[2*GQ + g*D + d]*a; }
    size_t base = ((size_t)trozo*NKV*GQ + kv*GQ + g);
    po[base*D + d] = OO; if (d == 0){ pm[base] = M; pl[base] = LL; } }
}
extern "C" __global__ void att2(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                                float* __restrict__ out, int ntrozos){
  int hq = blockIdx.x, d = threadIdx.x; float M = -1e30f;
  for (int t = 0; t < ntrozos; t++) M = fmaxf(M, pm[(size_t)t*NKV*GQ + hq]);
  float LL = 0.f, OO = 0.f;
  for (int t = 0; t < ntrozos; t++){ size_t b = (size_t)t*NKV*GQ + hq; float a = __expf(pm[b] - M); LL += pl[b]*a; OO += po[b*D + d]*a; }
  out[hq*D + d] = OO / LL;
}'''
ATT_EJES = {'warps_bloque': [1, 2, 4, 8], 'trozo': [32, 64, 128, 256, 512, 1024]}
att_mod = cp.RawModule(code=ATT_SRC, options=('-std=c++14',)); att1, att2 = att_mod.get_function('att1'), att_mod.get_function('att2')
att_out = cp.empty((NQ, D), cp.float32)
def att_comun(dat, i):   # forma comun en CuPy (varias pasadas), para comparar
    K, V = dat['copias'][i % 28]; q = dat['q'].astype(cp.float32).reshape(NKV, GQ, D)
    s = cp.einsum('lkd,kgd->kgl', K.astype(cp.float32), q) / np.sqrt(D); p = cp.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    return cp.einsum('kgl,lkd->kgd', p, V.astype(cp.float32)).reshape(NQ, D)
# ------------------------------------------------------------------ medidor comun
MODS = {}
def medir(pieza, cfg, rep=100):
    if pieza == 'mlp':
        key = (cfg['hilos_fila'], cfg['bytes_hilo'], cfg['desenrollar'])
        if key not in MODS:
            src = MLP_SRC.replace('{TPR}', str(key[0])).replace('{NW}', str(key[1] // 4)).replace('{UNR}', str(key[2]))
            m = cp.RawModule(code=src, options=('-std=c++14',)); MODS[key] = (m.get_function('norma'), m.get_function('k1q'), m.get_function('k2q'))
        kn, k1, k2 = MODS[key]; tpr, blk, na = cfg['hilos_fila'], cfg['hilos_grupo'], cfg['norma_aparte']
        def correr(i):
            Qg, Sg, Qu, Su, Qd, Sd = MLP_COPIAS[i % NB]
            if na: kn((1,), (256,), (x, gam, xng, np.int32(H), np.float32(EPS)))
            k1(((I*tpr + blk - 1)//blk,), (blk,), (x, gam, xng, Qg, Sg, Qu, Su, hbuf, np.int32(H), np.int32(I), np.float32(EPS), np.int32(na)), shared_mem=H*4)
            k2(((H*tpr + blk - 1)//blk,), (blk,), (Qd, Sd, hbuf, x, ybuf, np.int32(H), np.int32(I)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(MLP_REF - ybuf)) / cp.max(cp.abs(MLP_REF))); tol, byt = 1e-3, MLP_BYTES
    else:
        dat = KV[cfg['L']]; L, C, nwp = dat['L'], cfg['trozo'], cfg['warps_bloque']; nt = (L + C - 1) // C
        pm = cp.empty(nt*NQ, cp.float32); pl = cp.empty(nt*NQ, cp.float32); po = cp.empty(nt*NQ*D, cp.float32)
        def correr(i):
            K, V = dat['copias'][i % 28]
            att1((NKV, nt), (32*nwp,), (dat['q'], K, V, pm, pl, po, np.int32(L), np.int32(C), np.float32(1/np.sqrt(D))), shared_mem=nwp*(GQ*2 + GQ*D)*4)
            att2((NQ,), (D,), (pm, pl, po, att_out, np.int32(nt)))
        correr(0); cp.cuda.Stream.null.synchronize()
        err = float(cp.max(cp.abs(dat['ref'] - att_out)) / cp.max(cp.abs(dat['ref']))); tol, byt = 2e-3, dat['bytes']
    for i in range(8): correr(i)
    e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
    for i in range(rep): correr(i)
    e1.record(); e1.synchronize(); ms = cp.cuda.get_elapsed_time(e0, e1) / rep
    return ms, byt / ms / 1e6, err, err < tol
# ------------------------------------------------------------------ el buscador que aprende
REG = []; n = [0]
def probar(pieza, cfg, fase, rep=100):
    if n[0] >= N_PRUEBAS: return None
    t = time.perf_counter()
    try: ms, gbs, err, ok = medir(pieza, cfg, rep)
    except Exception as e: ms, gbs, err, ok = float('nan'), 0.0, float('nan'), False; print('  error:', str(e)[:100])
    dt = time.perf_counter() - t; n[0] += 1
    fila = {'n': n[0], 'pieza': pieza, 'fase': fase, **cfg, 'ms': ms, 'GBs': gbs, 'error': err, 'correcta': ok, 'segundos_prueba': round(dt, 3)}
    REG.append(fila)
    if n[0] % 25 == 0 or fase != 'A':
        trans = time.perf_counter() - T0
        print(f'[{n[0]:4d}/{N_PRUEBAS}] {pieza:8s} {fase} {cfg} -> {ms:.4f} ms, {gbs:5.0f} GB/s, error {err:.1e} {"OK" if ok else "NO"} | '
              f'{dt:.2f} s esta prueba | {trans/60:.1f} min en total | quedan ~{trans/n[0]*(N_PRUEBAS-n[0])/60:.1f} min', flush=True)
    return fila
def mediana(pieza, cfg, veces=5):
    fs = [probar(pieza, cfg, 'B', 200) for _ in range(veces)]; fs = [f for f in fs if f and f['correcta']]
    return float(np.median([f['ms'] for f in fs])) if fs else float('inf')
def buscar(pieza, ejes, extra):
    combos = [dict(zip(ejes, v), **extra) for v in itertools.product(*ejes.values())]
    for c in combos: probar(pieza, c, 'A')                                           # fase A
    vistas = [f for f in REG if f['pieza'] == pieza and f['fase'] == 'A' and f['correcta'] and all(f[k] == v for k, v in extra.items())]
    top = sorted(vistas, key=lambda f: f['ms'])[:5]
    if not top: return None, float('inf')
    cand = [({k: f[k] for k in list(ejes) + list(extra)}, mediana(pieza, {k: f[k] for k in list(ejes) + list(extra)})) for f in top]  # fase B
    mejor, mejor_ms = min(cand, key=lambda c: c[1])
    mejoro = True                                                                     # fase C: derivada medida
    while mejoro and n[0] < N_PRUEBAS:
        mejoro = False
        for eje, vals in ejes.items():
            i = vals.index(mejor[eje])
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    c = dict(mejor); c[eje] = vals[j]; m = mediana(pieza, c, 3)
                    if m < mejor_ms * 0.99: mejor, mejor_ms, mejoro = c, m, True
    return mejor, mejor_ms
print(f'Tarjeta: {TARJETA} | pruebas: {N_PRUEBAS} | MLP 4 bits: {MLP_BYTES/1e6:.1f} MB por bloque, {NB} bloques distintos')
res = {}
res['mlp'] = buscar('mlp', MLP_EJES, {})
for L in (1024, 4096): res[f'att{L}'] = buscar('atencion', ATT_EJES, {'L': L})
# rellena hasta N con repeticiones de las mejores (estabilidad) si sobran pruebas
while n[0] < N_PRUEBAS and any(c for c, _ in res.values()):
    for k, (cfg, _) in res.items():
        if cfg: probar('mlp' if k == 'mlp' else 'atencion', cfg, 'D', 200)
# atencion comun (CuPy) como referencia
comun = {}
for L in (1024, 4096):
    dat = KV[L]
    for i in range(4): att_comun(dat, i)
    cp.cuda.Stream.null.synchronize(); e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record()
    for i in range(50): att_comun(dat, i)
    e1.record(); e1.synchronize(); comun[L] = cp.cuda.get_elapsed_time(e0, e1) / 50
# ------------------------------------------------------------------ guardar
claves = sorted({k for f in REG for k in f}, key=lambda k: ['n','pieza','fase'].index(k) if k in ('n','pieza','fase') else 9)
with open('autoajuste_pruebas.csv', 'w') as fh:
    fh.write(','.join(claves) + '\n')
    for f in REG: fh.write(','.join(str(f.get(k, '')) for k in claves) + '\n')
total = time.perf_counter() - T0
dt_med = np.median([f['segundos_prueba'] for f in REG])
lin = [f'AUTOAJUSTE PX - {time.strftime("%Y-%m-%d %H:%M")} - {TARJETA}',
       f'Pruebas: {n[0]} | tiempo total: {total/60:.1f} min | mediana por prueba: {dt_med:.2f} s | incorrectas: {sum(not f["correcta"] for f in REG)}', '']
m_cfg, m_ms = res['mlp']
lin += ['1) MLP 4 bits (por bloque; 28 bloques por palabra)',
        f'   mejor: {m_cfg} -> {m_ms:.4f} ms, {MLP_BYTES/m_ms/1e6:.0f} GB/s, 28 bloques = {28*m_ms:.2f} ms por palabra']
for L in (1024, 4096):
    c, ms = res[f'att{L}']
    lin += [f'2) Atencion con {L} palabras de memoria (por capa)',
            f'   mejor: {c} -> {ms:.4f} ms ({KV[L]["bytes"]/ms/1e6:.0f} GB/s) | forma comun CuPy: {comun[L]:.4f} ms | PX {comun[L]/ms:.1f} veces mas rapida',
            f'   28 capas = {28*ms:.2f} ms por palabra']
estim = 28*m_ms + 28*res['att1024'][1]
lin += ['', f'ESTIMADO por palabra (solo MLP + atencion, 1 024 de memoria): {estim:.2f} ms | Ollama completo: 7.6 ms',
        'Falta para comparar el modelo entero: Q,K,V y salida de la atencion en 4 bits, capa final de palabras (151 936 x 1 536), y el bucle completo.',
        '', 'Estabilidad (fase D, repeticiones de las mejores):']
for k, (cfg, _) in res.items():
    vs = [f['ms'] for f in REG if f['fase'] == 'D' and all(f.get(a) == b for a, b in (cfg or {}).items())]
    if vs: lin.append(f'   {k}: {len(vs)} repeticiones, de {min(vs):.4f} a {max(vs):.4f} ms (variacion {100*(max(vs)-min(vs))/np.median(vs):.1f} %)')
open('autoajuste_resumen.txt', 'w', encoding='utf-8').write('\n'.join(lin) + '\n')
json.dump({k: v[0] for k, v in res.items()}, open('autoajuste_mejores.json', 'w'))
print('\n'.join(lin))
