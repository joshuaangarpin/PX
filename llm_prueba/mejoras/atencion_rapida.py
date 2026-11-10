"""MEJORA atencion_rapida (9 nov 2026, 12:15 Quebec, supervisor Claude).
Es fusion_qkv_rope (la mejor: 7,6322 ms en r876, pesos REALES Q4_K/Q6_K) con UN cambio: el nucleo de atencion att1.

Por que: la atencion con 1 024 palabras cuesta ~0,0166 ms por capa (x28 = ~0,46 ms por palabra) y solo llega a
~63 GB/s (atencion1024 en ESTADO_ACTUAL), cuando las matrices llegan a 165-185 GB/s. En att1 cada warp lee UNA
palabra de K y V (256 + 256 bytes), espera la memoria, calcula, y recien entonces pide la siguiente: 8 esperas en fila.
att1r pide primero las U palabras siguientes de K y V (todas a la vez, en registros) y luego calcula: las esperas se
solapan. El ORDEN de las cuentas es el mismo de att1 (mismas palabras por warp, mismo orden, misma reduccion entre
hilos, mismo softmax en linea, misma mezcla final): con trozo 32 y 4 warps el resultado es igual bit a bit a att1.
Con otros trozo/warps solo cambia el orden de suma en float32 (igual que los ejes de atencion1024 que ya se miden).
att2 no cambia (lee 'nt' trozos; se reservan pm/pl/po para el trozo mas chico).
Comprobacion honesta: antes de comparar se BORRAN logits, hh, qh, ao, po y K/V[pos] de las 28 capas; las 151 936
salidas deben coincidir con la referencia v1 (error < 5e-3) y la palabra elegida debe ser la misma. Bytes iguales.
Ejes nuevos: trozo_att [16, 32, 64], warps_att [2, 4], carga_att [4, 8] (palabras pedidas por adelantado). El resto
queda fijo en el mejor de qkv_rope. compara_con = 'mejora_fusion_qkv_rope'.
PRECAUCION: ganancia estimada ~0,1-0,25 ms (si la atencion sube de ~63 a ~120 GB/s), NO medida; puede no ganar si
nvcc ya adelantaba las lecturas solo. El bucle decide SE QUEDA o SE RETIRA.
No cambia piezas*.py ni ninguna mejora anterior (solo las importa)."""
import os, sys, gc, time, types, importlib.util
import numpy as np, cupy as cp
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)

NOMBRE = 'mejora_atencion_rapida'
BASE = 'mejora_fusion_qkv_rope'
MIN_GBS = 60.0
TROZO_MIN = 16

ATT_R = r"""
#include <cuda_fp16.h>
#define GQ 6
#define D 128
#define NKV 2
#define NW {NW}
#define CH {CH}
#define PW (CH / NW)
#define U {U}
extern "C" __global__ void att1r(const __half* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                                 float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po, int L, int C, float esc){
  int kv = blockIdx.x, trozo = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float qv[GQ][4], m[GQ], l[GQ], o[GQ][4];
  #pragma unroll
  for (int g = 0; g < GQ; g++){ m[g] = -1e30f; l[g] = 0.f;
    #pragma unroll
    for (int d = 0; d < 4; d++){ qv[g][d] = __half2float(q[(kv*GQ + g)*D + lane*4 + d]) * esc; o[g][d] = 0.f; } }
  int ini = trozo * CH;
  #pragma unroll 1
  for (int j0 = 0; j0 < PW; j0 += U){
    uint2 kk[U], vv[U];
    #pragma unroll
    for (int u = 0; u < U; u++){
      int p = ini + w + (j0 + u) * NW;
      if (j0 + u < PW && p < L){
        kk[u] = __ldg((const uint2*)(K + ((size_t)p*NKV + kv)*D + lane*4));
        vv[u] = __ldg((const uint2*)(V + ((size_t)p*NKV + kv)*D + lane*4));
      } else { kk[u] = make_uint2(0u, 0u); vv[u] = make_uint2(0u, 0u); }
    }
    #pragma unroll
    for (int u = 0; u < U; u++){
      int p = ini + w + (j0 + u) * NW;
      if (j0 + u < PW && p < L){
        float2 k0 = __half22float2(*(__half2*)&kk[u].x), k1 = __half22float2(*(__half2*)&kk[u].y);
        float2 v0 = __half22float2(*(__half2*)&vv[u].x), v1 = __half22float2(*(__half2*)&vv[u].y);
        #pragma unroll
        for (int g = 0; g < GQ; g++){
          float s = qv[g][0]*k0.x + qv[g][1]*k0.y + qv[g][2]*k1.x + qv[g][3]*k1.y;
          for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
          float mn = fmaxf(m[g], s), a = __expf(m[g] - mn), b = __expf(s - mn);
          l[g] = l[g]*a + b; o[g][0] = o[g][0]*a + b*v0.x; o[g][1] = o[g][1]*a + b*v0.y; o[g][2] = o[g][2]*a + b*v1.x; o[g][3] = o[g][3]*a + b*v1.y; m[g] = mn; }
      }
    }
  }
  extern __shared__ float sh[];
  float* yo = sh + w*(GQ*2 + GQ*D);
  #pragma unroll
  for (int g = 0; g < GQ; g++){ if (lane == 0){ yo[g] = m[g]; yo[GQ + g] = l[g]; }
    #pragma unroll
    for (int d = 0; d < 4; d++) yo[2*GQ + g*D + lane*4 + d] = o[g][d]; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < GQ*D; idx += blockDim.x){
    int g = idx / D, d = idx % D; float M = -1e30f;
    for (int ww = 0; ww < NW; ww++) M = fmaxf(M, sh[ww*(GQ*2 + GQ*D) + g]);
    float LL = 0.f, OO = 0.f;
    for (int ww = 0; ww < NW; ww++){ float* s2 = sh + ww*(GQ*2 + GQ*D); float a = __expf(s2[g] - M); LL += s2[GQ + g]*a; OO += s2[2*GQ + g*D + d]*a; }
    size_t base = ((size_t)trozo*NKV*GQ + kv*GQ + g);
    po[base*D + d] = OO; if (d == 0){ pm[base] = M; pl[base] = LL; } }
}
"""
_MODS = {}


def _anota(txt):
    try:
        with open(os.path.join(AQUI, 'resultados', 'ERRORES.txt'), 'a', encoding='utf-8') as fh:
            fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {NOMBRE}: {txt}\n')
    except OSError:
        pass


def _cargar(nombre_mod, archivo):
    spec = importlib.util.spec_from_file_location(nombre_mod, os.path.join(AQUI, 'mejoras', archivo))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _nucleo_att(nw, ch, u):
    if ch % nw or ch < nw:
        raise ValueError(f'trozo_att {ch} debe ser multiplo de warps_att {nw}')
    if (nw, ch, u) not in _MODS:
        src = ATT_R.replace('{NW}', str(nw)).replace('{CH}', str(ch)).replace('{U}', str(u))
        m = cp.RawModule(code=src, options=('-std=c++14',))
        _MODS[(nw, ch, u)] = m.get_function('att1r')
    return _MODS[(nw, ch, u)]


def _base_con_att(B, nw, ch, u):
    """copia de la base B donde K['att1'] lanza att1r con su propia rejilla (lo demas igual)."""
    kn = _nucleo_att(nw, ch, u)
    nt = (B.L + ch - 1) // ch
    grid, blk, shm = (B.NKV, nt), (32 * nw,), nw * (B.GQ * 2 + B.GQ * B.D) * 4
    K2 = dict(B._mod())

    def att1(_g, _b, args, shared_mem=0):
        kn(grid, blk, args, shared_mem=shm)
    K2['att1'] = att1
    Bp = types.SimpleNamespace(H=B.H, NQ=B.NQ, NKV=B.NKV, D=B.D, L=B.L, GQ=B.GQ, POS=B.POS, _mod=lambda: K2)
    return Bp, nt


def _medir(self, cfg, rep=100):
    try:
        cp.cuda.Device().synchronize()
        nw, ch, u = int(cfg['warps_att']), int(cfg['trozo_att']), int(cfg['carga_att'])
        clave = ('att', int(cfg['hilos_fila_chicas']), int(cfg['hilos_grupo_chicas']), int(cfg['filas_chicas']),
                 int(cfg['hilos_fila_bajada_q4']), int(cfg['hilos_fila_gu']), int(cfg['hilos_grupo_gu']), int(cfg['filas_gu']),
                 int(cfg['hilos_fila_qkv']), int(cfg['hilos_grupo_qkv']), int(cfg['filas_qkv']), nw, ch, u)
        Bp, nt = _base_con_att(self._B, nw, ch, u)
        if nt * self.NQ_ > self.pm.size:
            raise ValueError(f'trozo_att {ch} necesita {nt} trozos; reservado para {self.pm.size // self.NQ_}')
        self.nt = nt                                       # att2 lee self.nt al lanzarse (y al grabarse el grafo)
        if clave not in self.planes:
            self.planes[clave] = self._fr._plan_rope(self, Bp, self._gemv_v3(*clave[1:5]), clave[5:8], clave[8:11], self._fg)
        plan = self.planes[clave]

        def palabra():
            for op in plan:
                op()
        with self.s:
            if clave not in self.grafos:
                palabra(); self.s.synchronize()
                self.s.begin_capture(); palabra(); self.grafos[clave] = self.s.end_capture()
            gr = self.grafos[clave]
            hacer = lambda: gr.launch(self.s)
            # borrar todo lo que estos nucleos deben escribir: asi no puede "acertar" con valores viejos
            self.logits.fill(0); self.hh.fill(0); self.qh.fill(0); self.ao.fill(0); self.po.fill(0)
            for c in self.capas:
                c['K'][self._B.POS].fill(0); c['V'][self._B.POS].fill(0)
            hacer(); self.s.synchronize()
            err = float(cp.max(cp.abs(self.logits - self.ref)) / (cp.max(cp.abs(self.ref)) + 1e-12))
            igual = int(cp.argmax(self.logits)) == self.top
            for _ in range(3):
                hacer()
            e0, e1 = cp.cuda.Event(), cp.cuda.Event(); e0.record(self.s)
            for _ in range(rep):
                hacer()
            e1.record(self.s); e1.synchronize()
        ms = cp.cuda.get_elapsed_time(e0, e1) / rep
        if not (err < 5e-3 and igual):
            _anota(f'{cfg}: NO coincide con la cadena v1 (error {err:.2e}, misma palabra: {igual}); inf ms, no cuenta')
            return float('inf'), 0.0, err, True
        gbs = self.bytes / ms / 1e6
        if gbs < MIN_GBS:
            libre, total = cp.cuda.runtime.memGetInfo()
            _anota(f'{cfg}: tarjeta lenta ({ms:.1f} ms = {gbs:.0f} GB/s, libre {libre / 2**20:.0f} MB); inf ms, no cuenta')
            return float('inf'), 0.0, err, True
        return ms, gbs, err, True
    except Exception as e:
        _anota(f'{cfg}: fallo al medir: {e!r}; inf ms, no cuenta')
        return float('inf'), 0.0, float('nan'), True


def crear():
    try:
        fr = _cargar('base_fusion_qkv_rope_para_att', 'fusion_qkv_rope.py')
        pz = fr.crear()                                  # carga pesos, referencia v1, Q+K+V+RoPE, g+u+SiLU
        if not hasattr(pz, 'capas'):
            raise RuntimeError('no se pudo preparar la base fusion_qkv_rope (ver su linea en ERRORES.txt)')
        bytes_antes = pz.bytes
        B = pz._B
        pz.NQ_ = B.NQ
        ntmax = (B.L + TROZO_MIN - 1) // TROZO_MIN
        if pz.pm.size < ntmax * B.NQ:                    # mas trozos posibles: pm/pl/po mas grandes (solo memoria de trabajo)
            pz.pm, pz.pl = cp.zeros(ntmax * B.NQ, cp.float32), cp.zeros(ntmax * B.NQ, cp.float32)
            pz.po = cp.zeros(ntmax * B.NQ * B.D, cp.float32)
        cp.get_default_memory_pool().free_all_blocks(); cp.cuda.Device().synchronize()
        if pz.bytes != bytes_antes:
            raise ValueError(f'los bytes cambiaron ({bytes_antes} -> {pz.bytes})')
        pz._fr = fr
        pz.planes, pz.grafos = {}, {}
        pz.nombre, pz.compara_con = NOMBRE, BASE
        pz.ejes = {'grafo': [1], 'hilos_fila_chicas': [16], 'hilos_grupo_chicas': [64], 'filas_chicas': [4],
                   'hilos_fila_bajada_q4': [4], 'filas_gu': [4], 'hilos_fila_gu': [4], 'hilos_grupo_gu': [128],
                   'filas_qkv': [4], 'hilos_fila_qkv': [16], 'hilos_grupo_qkv': [64],
                   'trozo_att': [16, 32, 64], 'warps_att': [2, 4], 'carga_att': [4, 8]}
        pz.medir = types.MethodType(_medir, pz)
        _anota('AVISO (no es error): preparada; atencion att1r pide K/V por adelantado (mismo orden de cuentas que att1)')
        return pz
    except Exception as e:
        gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        return _Fallida(e)


class _Fallida:
    def __init__(self, e):
        self.nombre, self.por_palabra, self.bytes, self.compara_con = NOMBRE, 1, 1, BASE
        self.ejes = {'grafo': [1]}
        _anota(f'no se pudo preparar: {e!r}; se anota inf ms, no cuenta')

    def medir(self, cfg, rep=100):
        return float('inf'), 0.0, float('nan'), True
