"""PLUGIN BIBLIOTECA de la PX: guarda libros (no los lee).

Guarda, en local y sin internet:
  - el catalogo: titulo, autor, resumen del autor, de donde salio el resumen, anio, idioma, notas;
  - si se quiere, el libro entero (PDF, EPUB, TXT, DOCX...): una copia del archivo con su huella SHA-256,
    para comprobar despues que no cambio ni se danio (si la huella no coincide, se avisa: falla cerrado).
Nada se borra ni se reemplaza: un libro con el mismo titulo y autor no se duplica; un archivo distinto con el
mismo nombre se guarda aparte.

Uso facil (Josh): llenar biblioteca/entrada/catalogo_entrada.csv (se abre con Excel), poner los archivos de
los libros en biblioteca/entrada/ y hacer doble clic en BIBLIOTECA_PX.bat. Se crea biblioteca/CATALOGO.html.

Uso desde un programa:
  px_plugins.usar('biblioteca', {'accion': 'agregar', 'titulo': ..., 'autor': ..., 'resumen': ..., 'archivo': ruta})
  acciones: agregar, importar (desde la carpeta entrada), buscar (texto), listar, verificar, catalogo_html
"""
import csv, datetime, hashlib, html, os, re, shutil, sqlite3

NOMBRE = 'biblioteca'
DESCRIPCION = 'guarda libros: catalogo (titulo, autor, resumen del autor) y, si se quiere, el libro entero con su huella'

AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA = os.environ.get('PX_BIBLIOTECA', os.path.join(AQUI, 'biblioteca'))
COLUMNAS_CSV = ['titulo', 'autor', 'resumen', 'fuente_resumen', 'anio', 'idioma', 'archivo', 'notas']


def _rutas():
    r = {'base': CARPETA, 'libros': os.path.join(CARPETA, 'libros'), 'entrada': os.path.join(CARPETA, 'entrada'),
         'db': os.path.join(CARPETA, 'biblioteca.sqlite'), 'csv': os.path.join(CARPETA, 'entrada', 'catalogo_entrada.csv'),
         'html': os.path.join(CARPETA, 'CATALOGO.html')}
    for k in ('libros', 'entrada'):
        os.makedirs(r[k], exist_ok=True)
    if not os.path.exists(r['csv']):
        with open(r['csv'], 'w', newline='', encoding='utf-8-sig') as f:
            csv.writer(f, delimiter=';').writerow(COLUMNAS_CSV)
    return r


def _db():
    r = _rutas()
    con = sqlite3.connect(r['db'])
    con.execute("""CREATE TABLE IF NOT EXISTS libros(
        id INTEGER PRIMARY KEY AUTOINCREMENT, titulo TEXT NOT NULL, autor TEXT NOT NULL, resumen TEXT,
        fuente_resumen TEXT, anio TEXT, idioma TEXT, notas TEXT,
        archivo TEXT, sha256 TEXT, bytes INTEGER, agregado TEXT NOT NULL,
        UNIQUE(titulo, autor))""")
    return con, r


def _huella(ruta):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(1 << 20), b''):
            h.update(trozo)
    return h.hexdigest()


def _limpio(texto):
    t = re.sub(r'[^\w\- ]+', '', texto, flags=re.U).strip().replace(' ', '_')
    return t[:60] or 'libro'


def agregar(titulo, autor, resumen='', fuente_resumen='', anio='', idioma='', archivo='', notas=''):
    titulo, autor = (titulo or '').strip(), (autor or '').strip()
    if not titulo or not autor:
        raise ValueError('cada libro necesita titulo y autor')
    con, r = _db()
    try:
        ya = con.execute('SELECT id, archivo FROM libros WHERE titulo=? AND autor=?', (titulo, autor)).fetchone()
        destino = huella = None; tam = None
        if archivo:
            if not os.path.isfile(archivo):
                raise ValueError(f'no encuentro el archivo del libro: {archivo}')
            huella, tam = _huella(archivo), os.path.getsize(archivo)
            ext = os.path.splitext(archivo)[1].lower()
            destino = os.path.join(r['libros'], f'{_limpio(autor)}__{_limpio(titulo)}{ext}')
            if os.path.exists(destino) and _huella(destino) != huella:
                destino = os.path.join(r['libros'], f'{_limpio(autor)}__{_limpio(titulo)}__{huella[:8]}{ext}')
            if not os.path.exists(destino):
                shutil.copy2(archivo, destino)
            if _huella(destino) != huella:
                raise IOError(f'la copia de {archivo} no salio igual al original; no se guardo como valida')
        if ya:
            # no se borra nada: solo se completan los campos vacios (y el archivo si no tenia)
            campos = {'resumen': resumen, 'fuente_resumen': fuente_resumen, 'anio': anio, 'idioma': idioma, 'notas': notas}
            for k, v in campos.items():
                if v:
                    con.execute(f"UPDATE libros SET {k}=? WHERE id=? AND ({k} IS NULL OR {k}='')", (v, ya[0]))
            if destino and not ya[1]:
                con.execute('UPDATE libros SET archivo=?, sha256=?, bytes=? WHERE id=?', (os.path.relpath(destino, r['base']), huella, tam, ya[0]))
            con.commit()
            return {'id': ya[0], 'nuevo': False}
        cur = con.execute('INSERT INTO libros(titulo, autor, resumen, fuente_resumen, anio, idioma, notas, archivo, sha256, bytes, agregado) '
                          'VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                          (titulo, autor, resumen, fuente_resumen, str(anio or ''), idioma, notas,
                           os.path.relpath(destino, r['base']) if destino else None, huella, tam,
                           datetime.datetime.now().isoformat(timespec='seconds')))
        con.commit()
        return {'id': cur.lastrowid, 'nuevo': True}
    finally:
        con.close()


def importar():
    """lee entrada/catalogo_entrada.csv (separado por ; o ,) y guarda cada fila; los archivos se buscan en entrada/."""
    r = _rutas()
    with open(r['csv'], encoding='utf-8-sig', newline='') as f:
        muestra = f.read(4096); f.seek(0)
        sep = ';' if muestra.count(';') >= muestra.count(',') else ','
        filas = list(csv.DictReader(f, delimiter=sep))
    hechos, errores = [], []
    for i, fila in enumerate(filas, start=2):
        fila = {(k or '').strip().lower(): (v or '').strip() for k, v in fila.items()}
        if not any(fila.values()):
            continue
        arch = fila.get('archivo', '')
        if arch and not os.path.isabs(arch):
            arch = os.path.join(r['entrada'], arch)
        try:
            res = agregar(fila.get('titulo'), fila.get('autor'), fila.get('resumen', ''), fila.get('fuente_resumen', ''),
                          fila.get('anio', ''), fila.get('idioma', ''), arch, fila.get('notas', ''))
            hechos.append((fila.get('titulo'), 'nuevo' if res['nuevo'] else 'ya estaba (se completaron campos vacios)'))
        except Exception as e:
            errores.append(f'fila {i} ({fila.get("titulo") or "sin titulo"}): {e}')
    return {'guardados': hechos, 'errores': errores}


def buscar(texto=''):
    con, _ = _db()
    try:
        q = f'%{texto}%'
        filas = con.execute('SELECT id, titulo, autor, anio, idioma, resumen, fuente_resumen, archivo, sha256 FROM libros '
                            'WHERE titulo LIKE ? OR autor LIKE ? OR resumen LIKE ? OR notas LIKE ? ORDER BY autor, titulo',
                            (q, q, q, q)).fetchall()
    finally:
        con.close()
    claves = ['id', 'titulo', 'autor', 'anio', 'idioma', 'resumen', 'fuente_resumen', 'archivo', 'sha256']
    return [dict(zip(claves, f)) for f in filas]


def verificar():
    """comprueba que cada libro entero guardado sigue igual (misma huella)."""
    _, r = _db()
    malos, buenos = [], 0
    for l in buscar(''):
        if not l['archivo']:
            continue
        ruta = os.path.join(r['base'], l['archivo'])
        if not os.path.isfile(ruta):
            malos.append(f'falta el archivo de "{l["titulo"]}": {l["archivo"]}')
        elif _huella(ruta) != l['sha256']:
            malos.append(f'el archivo de "{l["titulo"]}" CAMBIO o se danio (la huella no coincide)')
        else:
            buenos += 1
    return {'bien': buenos, 'problemas': malos}


PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Biblioteca de la PX</title><style>
:root{--papel:#f4f1ea;--tinta:#2b2118;--suave:#76695c;--linea:#ddd3c4;--marca:#7a4b2a}
@media (prefers-color-scheme:dark){:root{--papel:#1c1814;--tinta:#ede5d8;--suave:#a89a89;--linea:#3a322a;--marca:#d29a6a}}
body{margin:0;background:var(--papel);color:var(--tinta);font:17px/1.55 Georgia,"Iowan Old Style",serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 40px}h1{font-size:30px;margin:0 0 4px;font-weight:normal}
.lead{color:var(--suave);margin:0 0 18px;font-family:system-ui,sans-serif;font-size:15px}
input{width:100%;box-sizing:border-box;font:16px system-ui,sans-serif;padding:10px 12px;border:1px solid var(--linea);border-radius:8px;background:transparent;color:var(--tinta)}
input:focus-visible{outline:3px solid var(--marca);outline-offset:2px}
article{border-bottom:1px solid var(--linea);padding:18px 2px}h2{font-size:21px;margin:0;font-weight:normal}
.autor{color:var(--marca);margin:2px 0 8px;font-style:italic}.resumen{margin:0 0 8px;max-width:70ch}
.meta{font:13px system-ui,sans-serif;color:var(--suave)}a{color:var(--marca)}
</style></head><body><main><h1>Biblioteca de la PX</h1><p class="lead">__LEAD__</p>
<label for="q" class="lead">Buscar por título, autor o resumen</label><input id="q" type="search" autocomplete="off">
<div id="lista">__LIBROS__</div></main><script>
const q=document.getElementById('q'),items=[...document.querySelectorAll('article')];
q.oninput=()=>{const t=q.value.toLowerCase();items.forEach(a=>a.hidden=t&&!a.textContent.toLowerCase().includes(t))};
</script></body></html>"""


def catalogo_html():
    _, r = _db()
    libros = buscar('')
    partes = []
    for l in libros:
        meta = [x for x in (l['anio'], l['idioma']) if x]
        if l['fuente_resumen']:
            meta.append(f'resumen: {l["fuente_resumen"]}')
        if l['archivo']:
            rel = l['archivo'].replace(os.sep, '/')
            meta.append(f'<a href="{html.escape(rel)}">libro entero</a> (huella {l["sha256"][:12]}…)')
        partes.append(f'<article><h2>{html.escape(l["titulo"])}</h2><p class="autor">{html.escape(l["autor"])}</p>'
                      + (f'<p class="resumen">{html.escape(l["resumen"])}</p>' if l['resumen'] else '')
                      + f'<p class="meta">{", ".join(html.escape(m) if not m.startswith("<a") else m for m in meta)}</p></article>')
    con_archivo = sum(1 for l in libros if l['archivo'])
    lead = f'{len(libros)} libros guardados, {con_archivo} con el libro entero. Todo queda en este computador.'
    with open(r['html'], 'w', encoding='utf-8') as f:
        f.write(PAGINA.replace('__LEAD__', html.escape(lead)).replace('__LIBROS__', '\n'.join(partes) or '<p class="lead">Todavía no hay libros.</p>'))
    return {'html': r['html'], 'libros': len(libros)}


def ejecutar(entrada):
    a = entrada.get('accion', 'listar')
    if a == 'agregar':
        return agregar(**{k: entrada.get(k, '') for k in ('titulo', 'autor', 'resumen', 'fuente_resumen', 'anio', 'idioma', 'archivo', 'notas')})
    if a == 'importar':
        return importar()
    if a == 'buscar':
        return {'libros': buscar(entrada.get('texto', ''))}
    if a == 'listar':
        return {'libros': buscar('')}
    if a == 'verificar':
        return verificar()
    if a == 'catalogo_html':
        return catalogo_html()
    raise ValueError(f'accion desconocida "{a}": usa agregar, importar, buscar, listar, verificar o catalogo_html')
