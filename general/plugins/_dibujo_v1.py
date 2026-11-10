"""PLUGIN DE DIBUJO de la PX: la PX calcula, este plugin dibuja.

Toma un problema PXL, le pide a la PX general (camino verificado px(), con su Reviewer) el estado en muchos
instantes seguidos (cuadros) y arma una pagina HTML animada, sola, sin internet: trayectorias, puntos que se
mueven, grafica contra el tiempo, boton de reproducir y barra para moverse en el tiempo.

Que dibujar se dice en el mismo .pxl con comentarios (la PX los ignora):
  # dibujo: trayectoria x y          -> plano x-y (por ejemplo un proyectil); un camino por sistema
  # dibujo: grafica y vy             -> esas variables contra el tiempo
  # dibujo: unidades x=m y=m vy=m/s  -> unidades para los ejes (opcional)
  # dibujo: cuadros 80               -> cuantos instantes pedir a la PX (opcional, 80 por defecto)
  # dibujo: sistemas 5               -> cuantos sistemas dibujar (opcional, 5 por defecto)
Sin lineas "# dibujo:", dibuja la grafica de todas las variables.
Precision: cada tramo entre cuadros lo resuelve la PX con la tolerancia del problema y su Reviewer; el estado final de
un tramo es el inicial del siguiente (los numeros no se redondean al dibujar).
"""
import json, os, sys, time, html
import numpy as np

NOMBRE = 'dibujo_v1'  # version 1 guardada (no se carga: el nombre del archivo empieza con _)
DESCRIPCION = 'dibuja y anima la solucion de un problema PXL (trayectorias y graficas), con los numeros de la PX'

AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)


def _opciones(texto):
    op = {'trayectoria': None, 'grafica': None, 'unidades': {}, 'cuadros': 80, 'sistemas': 5}
    for l in texto.splitlines():
        l = l.strip()
        if not l.lower().startswith('# dibujo:'):
            continue
        p = l.split(':', 1)[1].split()
        if not p:
            continue
        k, v = p[0].lower(), p[1:]
        if k == 'trayectoria' and len(v) == 2: op['trayectoria'] = v
        elif k == 'grafica': op['grafica'] = v
        elif k == 'unidades': op['unidades'] = dict(x.split('=', 1) for x in v if '=' in x)
        elif k == 'cuadros': op['cuadros'] = max(2, min(400, int(v[0])))
        elif k == 'sistemas': op['sistemas'] = max(1, min(20, int(v[0])))
    return op


def resolver_cuadros(archivo, cuadros, sistemas, tol=None):
    """-> tiempos (C+1), estados (C+1, S, NV), parametros (S, NP), nombres, dictamenes por tramo."""
    import px_general as G
    from pxl import cargar, leer
    pb = cargar(archivo); d = leer(open(archivo, encoding='utf-8').read(), archivo)
    try:
        be = G.GPU(); donde = 'tarjeta'
    except Exception:
        be = G.CPUC(); donde = 'procesador (C99)'
    tol = tol or pb['TOL'] or 1e-6
    S = sistemas
    Y = pb['y0'](S).astype(np.float64); P = pb['params'](S)
    T0, T1 = pb['T0'], pb['T1']
    ts = np.linspace(T0, T1, cuadros + 1)
    estados, dics = [Y.copy()], []
    for a, b in zip(ts[:-1], ts[1:]):
        tramo = dict(pb); tramo['T0'], tramo['T1'] = float(a), float(b)
        log, cuenta = [], [0]
        Y, st, dic = G.px(be, tramo, Y, P, tol, log, f'{pb["NOMBRE"]}_dibujo', cuenta)
        Y = np.asarray(Y, dtype=np.float64)[:, :pb['NV']]
        estados.append(Y.copy()); dics.append(dic)
    nombres_p = [p[0] for p in d['params']]
    return ts, np.array(estados), P[:, :len(nombres_p)], d['vars'][:pb['NV']], nombres_p, dics, donde, tol


PAGINA = r"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PX dibujo: __TITULO__</title><style>
:root{--fondo:#fafaf7;--tinta:#1f2328;--suave:#6b7280;--rejilla:#e5e7eb;--acento:#2563eb}
@media (prefers-color-scheme:dark){:root{--fondo:#16181d;--tinta:#e6e6e6;--suave:#9aa0a6;--rejilla:#2b2f36;--acento:#60a5fa}}
body{margin:0;background:var(--fondo);color:var(--tinta);font:15px/1.4 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:16px}h1{font-size:20px;margin:4px 0}p{color:var(--suave);margin:4px 0 12px}
.c{display:flex;gap:10px;align-items:center;margin:10px 0}button{font:inherit;padding:6px 14px;border-radius:8px;border:1px solid var(--rejilla);background:transparent;color:var(--tinta);cursor:pointer}
input[type=range]{flex:1}svg{width:100%;height:auto;display:block;border:1px solid var(--rejilla);border-radius:10px;margin:8px 0}
text{fill:var(--suave);font-size:12px}.t{fill:var(--tinta);font-size:14px}
</style></head><body><main>
<h1>__TITULO__</h1><p>__SUB__</p>
<div class="c"><button id="b">Reproducir</button><input id="r" type="range" min="0" max="0" value="0"><span id="tt"></span></div>
<div id="v"></div>
<p>Cada punto viene de la PX general (tolerancia __TOL__, en __DONDE__). Dictamen del Reviewer en los tramos: __DIC__.</p>
</main><script>
const D=__DATOS__;
const NS='http://www.w3.org/2000/svg',W=940,H=420,L=64,R=24,T=40,B=48;
const tonos=k=>`hsl(${(215+k*47)%360} 70% ${k==0?50:55}%)`;
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function escala(v0,v1,p0,p1){if(v1==v0){v1=v0+1}return v=>p0+(v-v0)/(v1-v0)*(p1-p0)}
function rango(a){let lo=Infinity,hi=-Infinity;for(const v of a){if(isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}}const m=(hi-lo)*0.05||1;return[lo-m,hi+m]}
function ejes(svg,x,y,xr,yr,nx,ny){for(let i=0;i<=5;i++){const vx=xr[0]+(xr[1]-xr[0])*i/5,vy=yr[0]+(yr[1]-yr[0])*i/5;
 el('line',{x1:x(vx),x2:x(vx),y1:T,y2:H-B,stroke:'var(--rejilla)'},svg);el('line',{x1:L,x2:W-R,y1:y(vy),y2:y(vy),stroke:'var(--rejilla)'},svg);
 el('text',{x:x(vx),y:H-B+16,'text-anchor':'middle'},svg).textContent=+vx.toPrecision(3);el('text',{x:L-6,y:y(vy)+4,'text-anchor':'end'},svg).textContent=+vy.toPrecision(3)}
 if(yr[0]<0&&yr[1]>0)el('line',{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:'var(--suave)','stroke-width':1.5},svg);
 el('text',{x:(L+W-R)/2,y:H-8,'text-anchor':'middle'},svg).textContent=nx;el('text',{x:14,y:T-14},svg).textContent=ny}
const vistas=[];const S=D.estados[0].length,C=D.t.length;
function col(i){return D.vars.indexOf(i)}
if(D.trayectoria){const [vx,vy]=D.trayectoria,ix=col(vx),iy=col(vy);
 const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':`Trayectoria ${vx}-${vy}`});document.getElementById('v').appendChild(svg);
 const ax=[],ay=[];D.estados.forEach(f=>f.forEach(s=>{ax.push(s[ix]);ay.push(s[iy])}));const xr=rango(ax),yr=rango(ay);
 const x=escala(xr[0],xr[1],L,W-R),y=escala(yr[0],yr[1],H-B,T);ejes(svg,x,y,xr,yr,`${vx} (${D.u[vx]||'-'})`,`${vy} (${D.u[vy]||'-'})`);
 el('text',{x:L,y:22,class:'t'},svg).textContent=`Trayectoria ${vy} contra ${vx}`;
 const caminos=[],puntos=[];for(let s=0;s<S;s++){caminos.push(el('polyline',{fill:'none',stroke:tonos(s),'stroke-width':2,'stroke-opacity':.85},svg));
  const c=el('circle',{r:7,fill:tonos(s)},svg);el('title',{},c).textContent=D.etq[s];puntos.push(c)}
 vistas.push(k=>{for(let s=0;s<S;s++){let pts='';for(let j=0;j<=k;j++)pts+=x(D.estados[j][s][ix])+','+y(D.estados[j][s][iy])+' ';caminos[s].setAttribute('points',pts);
  puntos[s].setAttribute('cx',x(D.estados[k][s][ix]));puntos[s].setAttribute('cy',y(D.estados[k][s][iy]))}})}
for(const v of D.grafica){const iv=col(v);if(iv<0)continue;
 const svg=el('svg',{viewBox:`0 0 ${W} ${H*0.7}`,role:'img','aria-label':`${v} contra el tiempo`});document.getElementById('v').appendChild(svg);
 const Hh=H*0.7,a=[];D.estados.forEach(f=>f.forEach(s=>a.push(s[iv])));const yr=rango(a),xr=[D.t[0],D.t[C-1]];
 const x=escala(xr[0],xr[1],L,W-R),y=escala(yr[0],yr[1],Hh-B,T);
 for(let i=0;i<=5;i++){const vy=yr[0]+(yr[1]-yr[0])*i/5;el('line',{x1:L,x2:W-R,y1:y(vy),y2:y(vy),stroke:'var(--rejilla)'},svg);el('text',{x:L-6,y:y(vy)+4,'text-anchor':'end'},svg).textContent=+vy.toPrecision(3)}
 for(let i=0;i<=5;i++){const vx=xr[0]+(xr[1]-xr[0])*i/5;el('text',{x:x(vx),y:Hh-B+16,'text-anchor':'middle'},svg).textContent=+vx.toPrecision(3)}
 if(yr[0]<0&&yr[1]>0)el('line',{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:'var(--suave)','stroke-width':1.5},svg);
 el('text',{x:(L+W-R)/2,y:Hh-8,'text-anchor':'middle'},svg).textContent=`t (${D.u.t||'s'})`;el('text',{x:L,y:22,class:'t'},svg).textContent=`${v} (${D.u[v]||'-'}) contra el tiempo`;
 const lineas=[],marca=el('line',{y1:T,y2:Hh-B,stroke:'var(--suave)','stroke-dasharray':'4 4'},svg);
 for(let s=0;s<S;s++){lineas.push(el('polyline',{fill:'none',stroke:tonos(s),'stroke-width':2},svg))}
 vistas.push(k=>{marca.setAttribute('x1',x(D.t[k]));marca.setAttribute('x2',x(D.t[k]));for(let s=0;s<S;s++){let pts='';for(let j=0;j<=k;j++)pts+=x(D.t[j])+','+y(D.estados[j][s][iv])+' ';lineas[s].setAttribute('points',pts)}})}
const r=document.getElementById('r'),b=document.getElementById('b'),tt=document.getElementById('tt');r.max=C-1;
function ver(k){vistas.forEach(f=>f(k));tt.textContent=`t = ${(+D.t[k]).toPrecision(4)} ${D.u.t||'s'}`}
r.oninput=()=>ver(+r.value);let id=null;
b.onclick=()=>{if(id){clearInterval(id);id=null;b.textContent='Reproducir';return}if(+r.value>=C-1)r.value=0;b.textContent='Pausa';
 id=setInterval(()=>{const k=+r.value+1;if(k>=C){clearInterval(id);id=null;b.textContent='Reproducir';return}r.value=k;ver(k)},40)};
r.value=C-1;ver(C-1);
</script></body></html>"""


def ejecutar(entrada):
    archivo = os.path.abspath(entrada['pxl'])
    texto = open(archivo, encoding='utf-8').read()
    op = _opciones(texto)
    if entrada.get('cuadros'): op['cuadros'] = int(entrada['cuadros'])
    t0 = time.perf_counter()
    ts, E, P, vars_, nomp, dics, donde, tol = resolver_cuadros(archivo, op['cuadros'], op['sistemas'], entrada.get('tolerancia'))
    seg = time.perf_counter() - t0
    graf = op['grafica'] if op['grafica'] is not None else ([] if op['trayectoria'] else vars_)
    etq = [', '.join(f'{n} = {P[s, k]:.4g}' for k, n in enumerate(nomp)) or f'sistema {s + 1}' for s in range(E.shape[1])]
    datos = {'t': ts.tolist(), 'estados': E.tolist(), 'vars': vars_, 'trayectoria': op['trayectoria'], 'grafica': graf,
             'u': op['unidades'], 'etq': etq}
    nombre = os.path.splitext(os.path.basename(archivo))[0]
    resumen_dic = ', '.join(f'{d} x{dics.count(d)}' for d in sorted(set(map(str, dics))))
    sub = (f'{E.shape[1]} sistemas ({"; ".join(etq)}), {op["cuadros"]} cuadros de t = {ts[0]:g} a {ts[-1]:g}. '
           f'Calculado por la PX en {seg:.1f} s.')
    pag = (PAGINA.replace('__TITULO__', html.escape(nombre)).replace('__SUB__', html.escape(sub))
           .replace('__TOL__', f'{tol:g}').replace('__DONDE__', html.escape(donde)).replace('__DIC__', html.escape(resumen_dic))
           .replace('__DATOS__', json.dumps(datos)))
    salida = entrada.get('salida') or os.path.join(os.path.dirname(archivo), f'{nombre}_dibujo.html')
    with open(salida, 'w', encoding='utf-8') as f:
        f.write(pag)
    return {'html': salida, 'segundos': seg, 'dictamenes': dics, 'cuadros': op['cuadros'], 'sistemas': E.shape[1]}
