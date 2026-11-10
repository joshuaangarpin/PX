"""PLUGIN DE DIBUJO de la PX (version 2, 9 nov 2026): la PX calcula, este plugin dibuja.
Cambios contra la v1 (guardada en plugins/_dibujo_v1.py): titulo tomado del .pxl, un solo color de claro a oscuro
segun el parametro, etiqueta "k = ..." al final de cada curva, tabla de valores en el instante elegido, suelo
nombrado, barra y boton accesibles (teclado, lector de pantalla, reducir movimiento) y numeros que no saltan.

Toma un problema PXL, le pide a la PX general (camino verificado px(), con su Reviewer) el estado en muchos
instantes seguidos (cuadros) y arma una pagina HTML animada, sola, sin internet: trayectorias, puntos que se
mueven, grafica contra el tiempo, boton de reproducir y barra para moverse en el tiempo.

Que dibujar se dice en el mismo .pxl con comentarios (la PX los ignora):
  # dibujo: trayectoria x y          -> plano x-y (por ejemplo un proyectil); un camino por sistema
  # dibujo: grafica y vy             -> esas variables contra el tiempo
  # dibujo: unidades x=m y=m vy=m/s  -> unidades para los ejes (opcional)
  # dibujo: cuadros 80               -> cuantos instantes pedir a la PX (opcional, 80 por defecto)
  # dibujo: sistemas 5               -> cuantos sistemas dibujar (opcional, 5 por defecto)
  # dibujo: suelo                    -> en la trayectoria, marca y = 0 como el suelo (opcional)
Sin lineas "# dibujo:", dibuja la grafica de todas las variables.
Precision: cada tramo entre cuadros lo resuelve la PX con la tolerancia del problema y su Reviewer; el estado final de
un tramo es el inicial del siguiente (los numeros no se redondean al dibujar).
"""
import json, os, sys, time, html
import numpy as np

NOMBRE = 'dibujo'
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
        elif k == 'suelo': op['suelo'] = True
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
<title>__TITULO__</title><style>
:root{--papel:#eef2f3;--hoja:#f8fafb;--tinta:#172a3a;--suave:#5b6b78;--rejilla:#d3dce1;--serie:31,111,178;--suelo:#8a6f4e;--foco:#1f6fb2}
@media (prefers-color-scheme:dark){:root{--papel:#11181e;--hoja:#17212a;--tinta:#e3e9ee;--suave:#93a3b0;--rejilla:#2a3742;--serie:120,178,232;--suelo:#b89a74;--foco:#78b2e8}}
*{box-sizing:border-box}
body{margin:0;background:var(--papel);color:var(--tinta);font:16px/1.5 Bahnschrift,"DIN Alternate","Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:0 auto;padding:20px 16px 32px}
h1{font-size:28px;line-height:1.2;font-weight:600;margin:0 0 6px;letter-spacing:-.01em}
.lead{color:var(--suave);margin:0 0 18px;max-width:72ch}
figure{margin:0 0 16px;background:var(--hoja);border:1px solid var(--rejilla);border-radius:12px;padding:12px 12px 6px}
figcaption{font-weight:600;margin:2px 4px 6px}
svg{width:100%;height:auto;display:block}
svg text{fill:var(--suave);font-size:12px}
.controles{display:flex;gap:14px;align-items:center;margin:4px 4px 10px;flex-wrap:wrap}
button{font:inherit;font-weight:600;padding:8px 18px;border-radius:999px;border:0;background:var(--tinta);color:var(--papel);cursor:pointer;min-width:120px}
button:focus-visible,input:focus-visible{outline:3px solid var(--foco);outline-offset:3px}
label{display:flex;gap:10px;align-items:center;flex:1;min-width:220px}
input[type=range]{flex:1;accent-color:var(--foco)}
output{min-width:9ch;text-align:right;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:6px 10px;text-align:right;border-bottom:1px solid var(--rejilla)}
th:first-child,td:first-child{text-align:left}
th{color:var(--suave);font-weight:500}
.muestra{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px;vertical-align:-1px}
.nota{color:var(--suave);font-size:14px;margin:14px 4px 0}
@media (max-width:600px){h1{font-size:23px}table{font-size:13px}th,td{padding:5px 6px}}
</style></head><body><main>
<h1>__TITULO__</h1>
<p class="lead">__SUB__</p>
<div id="v"></div>
<p class="nota">__NOTA__</p>
</main><script>
const D=__DATOS__;
const NS='http://www.w3.org/2000/svg',W=Math.max(360,Math.min(940,(document.getElementById('v').clientWidth||940)-26)),L=58,R=W<600?84:110,T=16,B=46;
const S=D.estados[0].length,C=D.t.length;
const tono=s=>`rgba(var(--serie),${S>1?0.35+0.65*s/(S-1):1})`;
const fmt=v=>{const a=Math.abs(v);return a!==0&&(a<1e-3||a>=1e5)?v.toExponential(2):(+v.toPrecision(4)).toString()};
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function escala(v0,v1,p0,p1){if(v1==v0)v1=v0+1;return v=>p0+(v-v0)/(v1-v0)*(p1-p0)}
function rango(a){let lo=Infinity,hi=-Infinity;for(const v of a)if(isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}const m=(hi-lo)*0.06||1;return[lo-m,hi+m]}
function marcas(r,n){const paso0=(r[1]-r[0])/n,e=Math.pow(10,Math.floor(Math.log10(paso0))),f=paso0/e,paso=(f<1.5?1:f<3?2:f<7?5:10)*e,out=[];
  for(let v=Math.ceil(r[0]/paso)*paso;v<=r[1]+paso*1e-9;v+=paso)out.push(Math.abs(v)<paso*1e-9?0:+v.toPrecision(12));return out}
function rejilla(svg,x,y,xr,yr,H,nx,ny){
  for(const vx of marcas(xr,W<600?4:6)){el('line',{x1:x(vx),x2:x(vx),y1:T,y2:H-B,stroke:'var(--rejilla)'},svg);el('text',{x:x(vx),y:H-B+18,'text-anchor':'middle'},svg).textContent=fmt(vx)}
  for(const vy of marcas(yr,5)){el('line',{x1:L,x2:W-R,y1:y(vy),y2:y(vy),stroke:'var(--rejilla)'},svg);el('text',{x:L-8,y:y(vy)+4,'text-anchor':'end'},svg).textContent=fmt(vy)}
  el('text',{x:(L+W-R)/2,y:H-6,'text-anchor':'middle'},svg).textContent=nx;
  const ey=el('text',{x:14,y:(T+H-B)/2,'text-anchor':'middle',transform:`rotate(-90 14 ${(T+H-B)/2})`},svg);ey.textContent=ny}
function figura(titulo,H,etiqueta){const f=document.createElement('figure'),c=document.createElement('figcaption');c.textContent=titulo;f.appendChild(c);
  const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':etiqueta},f);document.getElementById('v').appendChild(f);return [f,svg]}
const col=v=>D.vars.indexOf(v),u=v=>D.u[v]?` (${D.u[v]})`:'';
const vistas=[];
let figPrincipal=null;
if(D.trayectoria){const [vx,vy]=D.trayectoria,ix=col(vx),iy=col(vy),H=440;
  const [f,svg]=figura(`Trayectoria: ${vy} contra ${vx}`,H,`Trayectoria de ${S} sistemas, ${vy} contra ${vx}`);figPrincipal=f;
  const ax=[],ay=[];D.estados.forEach(fr=>fr.forEach(s=>{ax.push(s[ix]);ay.push(s[iy])}));const xr=rango(ax),yr=rango(ay);
  const x=escala(xr[0],xr[1],L,W-R),y=escala(yr[0],yr[1],H-B,T);rejilla(svg,x,y,xr,yr,H,vx+u(vx),vy+u(vy));
  if(D.suelo&&yr[0]<0&&yr[1]>0){el('line',{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:'var(--suelo)','stroke-width':2.5},svg);
    const ts=el('text',{x:L+6,y:y(0)-6},svg);ts.textContent='suelo';ts.style.fill='var(--suelo)'}
  const caminos=[],puntos=[],etqs=[];
  for(let s=0;s<S;s++){caminos.push(el('polyline',{fill:'none',stroke:tono(s),'stroke-width':2.5,'stroke-linejoin':'round'},svg))}
  for(let s=0;s<S;s++){const c=el('circle',{r:7,fill:tono(s),stroke:'var(--hoja)','stroke-width':2},svg);el('title',{},c).textContent=D.etq[s];puntos.push(c);
    const t=el('text',{'font-size':13},svg);t.style.fill='var(--tinta)';t.textContent=D.etq[s];etqs.push(t)}
  vistas.push(k=>{const usados=[];for(let s=0;s<S;s++){let p='';for(let j=0;j<=k;j++)p+=x(D.estados[j][s][ix]).toFixed(1)+','+y(D.estados[j][s][iy]).toFixed(1)+' ';
    caminos[s].setAttribute('points',p);const px=x(D.estados[k][s][ix]),py=y(D.estados[k][s][iy]);puntos[s].setAttribute('cx',px);puntos[s].setAttribute('cy',py);
    let ly=py+4;for(const o of usados)if(Math.abs(o-ly)<15)ly=o+15;usados.push(ly);
    etqs[s].setAttribute('x',Math.min(px+12,W-R+6));etqs[s].setAttribute('y',ly)}})}
const tabla=document.createElement('figure');
tabla.innerHTML=`<figcaption id="ct"></figcaption><table><thead><tr><th>Sistema</th>${D.vars.map(v=>`<th>${v}${u(v)}</th>`).join('')}</tr></thead><tbody></tbody></table>`;
const cuerpo=tabla.querySelector('tbody'),filas=[];
for(let s=0;s<S;s++){const tr=document.createElement('tr');tr.innerHTML=`<td><span class="muestra" style="background:${tono(s)}"></span>${D.etq[s]}</td>`+D.vars.map(()=>'<td></td>').join('');cuerpo.appendChild(tr);filas.push(tr)}
vistas.push(k=>{tabla.querySelector('#ct').textContent=`Valores en t = ${fmt(D.t[k])}${D.u.t?' '+D.u.t:''}`;
  for(let s=0;s<S;s++){const tds=filas[s].children;D.vars.forEach((v,i)=>{tds[i+1].textContent=fmt(D.estados[k][s][i])})}});
for(const v of D.grafica){const iv=col(v);if(iv<0)continue;const H=300;
  const [f,svg]=figura(`${v}${u(v)} contra el tiempo`,H,`${v} contra el tiempo para ${S} sistemas`);
  const a=[];D.estados.forEach(fr=>fr.forEach(s=>a.push(s[iv])));const yr=rango(a),xr=[D.t[0],D.t[C-1]];
  const x=escala(xr[0],xr[1],L,W-R),y=escala(yr[0],yr[1],H-B,T);rejilla(svg,x,y,xr,yr,H,'t'+(D.u.t?` (${D.u.t})`:''),v+u(v));
  if(yr[0]<0&&yr[1]>0)el('line',{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:'var(--suave)','stroke-width':1},svg);
  const marca=el('line',{y1:T,y2:H-B,stroke:'var(--suave)','stroke-dasharray':'4 4'},svg),lineas=[];
  for(let s=0;s<S;s++)lineas.push(el('polyline',{fill:'none',stroke:tono(s),'stroke-width':2.5},svg));
  vistas.push(k=>{marca.setAttribute('x1',x(D.t[k]));marca.setAttribute('x2',x(D.t[k]));
    for(let s=0;s<S;s++){let p='';for(let j=0;j<=k;j++)p+=x(D.t[j]).toFixed(1)+','+y(D.estados[j][s][iv]).toFixed(1)+' ';lineas[s].setAttribute('points',p)}})}
const ctl=document.createElement('div');ctl.className='controles';
ctl.innerHTML=`<button id="b" type="button">Reproducir</button><label for="r">Tiempo<input id="r" type="range" min="0" max="${C-1}" value="${C-1}" aria-describedby="tt"></label><output id="tt" for="r" aria-live="polite"></output>`;
(figPrincipal||document.getElementById('v').firstChild||document.getElementById('v')).appendChild(ctl);
document.getElementById('v').insertBefore(tabla,(figPrincipal&&figPrincipal.nextSibling)||document.getElementById('v').firstChild);
const r=ctl.querySelector('#r'),b=ctl.querySelector('#b'),tt=ctl.querySelector('#tt');
const quieto=matchMedia('(prefers-reduced-motion: reduce)').matches;
function ver(k){vistas.forEach(f=>f(k));tt.value=`t = ${fmt(D.t[k])}${D.u.t?' '+D.u.t:''}`}
r.oninput=()=>ver(+r.value);let id=null;
function parar(){clearInterval(id);id=null;b.textContent='Reproducir'}
b.onclick=()=>{if(id)return parar();if(quieto){r.value=C-1;ver(C-1);return}if(+r.value>=C-1){r.value=0;ver(0)}b.textContent='Pausar';
  id=setInterval(()=>{const k=+r.value+1;if(k>=C)return parar();r.value=k;ver(k)},40)};
ver(C-1);
</script></body></html>"""


def _titulo(texto, nombre):
    for l in texto.splitlines():
        l = l.strip()
        if l.startswith('#') and not l.lower().startswith('# dibujo:'):
            t = l.lstrip('#').strip().rstrip('.')
            t = t.split('(')[0].strip() if '(' in t else t
            if t:
                return t
    return nombre.replace('_', ' ')


def ejecutar(entrada):
    archivo = os.path.abspath(entrada['pxl'])
    texto = open(archivo, encoding='utf-8').read()
    op = _opciones(texto)
    if entrada.get('cuadros'): op['cuadros'] = int(entrada['cuadros'])
    t0 = time.perf_counter()
    ts, E, P, vars_, nomp, dics, donde, tol = resolver_cuadros(archivo, op['cuadros'], op['sistemas'], entrada.get('tolerancia'))
    seg = time.perf_counter() - t0
    if P.shape[1]:                                   # ordenar por el primer parametro: el tono va de claro a oscuro
        orden = np.argsort(P[:, 0], kind='stable'); E = E[:, orden, :]; P = P[orden]
    graf = op['grafica'] if op['grafica'] is not None else ([] if op['trayectoria'] else vars_)
    etq = [', '.join(f'{n} = {P[s, k]:.3g}' for k, n in enumerate(nomp)) or f'sistema {s + 1}' for s in range(E.shape[1])]
    datos = {'t': ts.tolist(), 'estados': E.tolist(), 'vars': vars_, 'trayectoria': op['trayectoria'], 'grafica': graf,
             'u': op['unidades'], 'etq': etq, 'suelo': bool(op.get('suelo'))}
    nombre = os.path.splitext(os.path.basename(archivo))[0]
    titulo = _titulo(texto, nombre)
    nd = {str(d) for d in dics}
    verif = (f'los {len(dics)} tramos quedaron DENTRO de la tolerancia' if nd == {'DENTRO'}
             else 'dictamenes por tramo: ' + ', '.join(f'{d} {sum(str(x) == d for x in dics)}' for d in sorted(nd)))
    sub = (f'{E.shape[1]} casos de "{nombre}.pxl" calculados por la PX general, de t = {ts[0]:g} a {ts[-1]:g}'
           f'{" " + op["unidades"].get("t", "") if op["unidades"].get("t") else ""}, en {op["cuadros"]} instantes. '
           'Mueve la barra para ver cualquier instante.')
    nota = (f'Cada número sale de la PX general ({donde}, tolerancia {tol:g}, {seg:.1f} s): {verif}. '
            'El dibujo no redondea los números; solo los muestra.')
    pag = (PAGINA.replace('__TITULO__', html.escape(titulo)).replace('__SUB__', html.escape(sub))
           .replace('__NOTA__', html.escape(nota)).replace('__DATOS__', json.dumps(datos)))
    salida = entrada.get('salida') or os.path.join(os.path.dirname(archivo), f'{nombre}_dibujo.html')
    with open(salida, 'w', encoding='utf-8') as f:
        f.write(pag)
    return {'html': salida, 'segundos': seg, 'dictamenes': dics, 'cuadros': op['cuadros'], 'sistemas': E.shape[1]}
