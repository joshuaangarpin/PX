"""PX-EQUILIBRIO: la PX como guardiana de los recursos del PC (LI-1.4R-PX, patente CA 3,324,737).
Vigila todos los programas y, cuando uno se dispara o se cuelga, le baja la prioridad para que los IMPORTANTES no sufran.
Usa las MISMAS reglas de la PX v4 que deciden precision y motor:
  - un cambio a la vez (el programa que mas molesta y menos importa),
  - bloqueo: tras un cambio espera N ciclos antes de tocar otra cosa,
  - devolucion: si el programa vuelve a portarse bien K ciclos seguidos, se le devuelve lo que tenia.
Que puede hacer (todo reversible, y al salir devuelve todo como estaba):
  nivel 1: prioridad 'por debajo de lo normal'   nivel 2: prioridad 'baja'   nivel 3: + limitado a la mitad de los nucleos
Que NO hace nunca: cerrar, pausar ni tocar programas del sistema. Si un programa sigue colgado, solo lo AVISA.
Solo baja mas alla del nivel 1 si el PC esta saturado o la ventana no responde (si sobra procesador, bajarlo no ayuda a nadie).
Modos:  python px_equilibrio.py              -> OBSERVAR: solo anota lo que haria (no toca nada)
        python px_equilibrio.py --actuar     -> ACTUAR
Importancia: archivo px_importancia.json, por ejemplo {"python.exe": "alta", "chrome.exe": "baja"}  (alta/normal/baja)
Registro: px_equilibrio.log"""
import os, sys, time, json, datetime, collections
try:
    import psutil
except ImportError:
    import subprocess; subprocess.call([sys.executable, '-m', 'pip', 'install', '--quiet', 'psutil']); import psutil

ACTUAR = '--actuar' in sys.argv
CICLO = float(os.environ.get('PXE_CICLO', '2'))          # segundos entre revisiones
N_BLOQUEO, K_DEVOLUCION = 5, 15                          # ciclos (reglas PX v4)
VENTANA = 15                                             # ciclos que se miran para decidir (30 s)
CPU_DISPARADO = 90.0                                     # % de UN nucleo, sostenido toda la ventana
PRESION_CPU, PRESION_RAM = 85.0, 90.0                    # % del PC: por encima, hay que repartir
FUGA_MB, FUGA_FRAC = 500.0, .5                           # crecimiento de memoria sin parar en la ventana = posible fuga
NUCLEOS = psutil.cpu_count() or 1
PROTEGIDOS = {'system', 'system idle process', 'registry', 'smss.exe', 'csrss.exe', 'wininit.exe', 'winlogon.exe',
              'services.exe', 'lsass.exe', 'svchost.exe', 'dwm.exe', 'explorer.exe', 'msmpeng.exe', 'fontdrvhost.exe',
              'memory compression', 'audiodg.exe', 'spoolsv.exe', 'searchindexer.exe', 'taskmgr.exe',
              'systemd', 'init', 'kthreadd', 'sshd', 'xorg', 'gnome-shell'}
PESO = {'alta': 3.0, 'normal': 1.0, 'baja': .3}
if os.name == 'nt':
    NIVELES = [None, psutil.BELOW_NORMAL_PRIORITY_CLASS, psutil.IDLE_PRIORITY_CLASS, psutil.IDLE_PRIORITY_CLASS]
else:
    NIVELES = [None, 5, 15, 15]

def log(msg):
    linea = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {'[ACTUA]' if ACTUAR else '[OBSERVA]'} {msg}"
    print(linea, flush=True)
    with open('px_equilibrio.log', 'a', encoding='utf-8') as f: f.write(linea+'\n')

def importancia():
    try: d = json.load(open('px_importancia.json', encoding='utf-8'))
    except Exception: d = {}
    d.setdefault(os.path.basename(sys.executable).lower(), 'normal')
    return {k.lower(): v for k, v in d.items()}

def colgados():
    """Windows: programas con ventanas que 'No responden' (IsHungAppWindow)."""
    if os.name != 'nt': return set()
    import ctypes
    from ctypes import wintypes
    u = ctypes.windll.user32; pids = set()
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(h, _):
        if u.IsWindowVisible(h) and u.IsHungAppWindow(h):
            pid = wintypes.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(pid)); pids.add(pid.value)
        return True
    u.EnumWindows(cb, 0); return pids

class Vigilado:
    def __init__(s, p):
        s.p = p; s.nombre = (p.name() or '?').lower(); s.script = ''
        try: s.script = next((os.path.basename(c).lower() for c in p.cmdline() if c.lower().endswith(('.py', '.bat', '.jar'))), '')
        except Exception: pass
        s.cpu = collections.deque(maxlen=VENTANA)
        s.ram = collections.deque(maxlen=VENTANA); s.colgado = collections.deque(maxlen=VENTANA)
        s.nivel = 0; s.orig = None; s.orig_af = None; s.sanos = 0; s.bloqueo = 0; s.paciencia = 1; s.devuelto = False; s.p.cpu_percent(None)

    def mide(s, colg):
        s.cpu.append(s.p.cpu_percent(None)); s.ram.append(s.p.memory_info().rss/2**20); s.colgado.append(s.p.pid in colg)

    def problemas(s):
        lleno = len(s.cpu) == VENTANA; r = []
        if lleno and min(s.cpu) >= CPU_DISPARADO: r.append(f'procesador disparado ({min(s.cpu):.0f}-{max(s.cpu):.0f}% de un nucleo durante {VENTANA*CICLO:.0f} s)')
        if lleno and all(b >= a for a, b in zip(s.ram, list(s.ram)[1:])) and s.ram[-1]-s.ram[0] > max(FUGA_MB, FUGA_FRAC*s.ram[0]):
            r.append(f'memoria creciendo sin parar ({s.ram[0]:.0f} -> {s.ram[-1]:.0f} MB)')
        if sum(s.colgado) >= 3: r.append('ventana que no responde')
        return r

    def aplica(s, nivel):
        """cambia la prioridad (y en el nivel 3 los nucleos). Guarda lo original para devolverlo."""
        if s.orig is None: s.orig = s.p.nice()
        if s.orig_af is None and hasattr(s.p, 'cpu_affinity'):
            try: s.orig_af = s.p.cpu_affinity()
            except Exception: s.orig_af = None
        if ACTUAR:
            s.p.nice(s.orig if nivel == 0 else NIVELES[nivel])
            if hasattr(s.p, 'cpu_affinity') and s.orig_af:
                s.p.cpu_affinity(s.orig_af if nivel < 3 else s.orig_af[:max(1, len(s.orig_af)//2)])
        s.nivel = nivel
        if ACTUAR: guarda_estado(VIGILADOS)

ESTADO = 'px_equilibrio_estado.json'
VIGILADOS = {}
def guarda_estado(vig):
    """v2: guarda la prioridad ORIGINAL de cada programa tocado, para devolverla aunque esta ventana se cierre con la X"""
    d = {}
    for v in vig.values():
        if v.nivel > 0 and v.orig is not None:
            try: d[str(v.p.pid)] = {'creado': v.p.create_time(), 'nombre': v.nombre, 'prioridad': v.orig, 'nucleos': v.orig_af}
            except Exception: pass
    try:
        with open(ESTADO, 'w') as f: json.dump(d, f)
    except Exception: pass
def restaura_pendientes():
    """al arrancar: si la vez anterior se cerro sin devolver, devuelve ahora (solo al MISMO programa: mismo pid y misma hora de inicio)"""
    try: d = json.load(open(ESTADO))
    except Exception: return
    for pid, e in d.items():
        try:
            p = psutil.Process(int(pid))
            if abs(p.create_time()-e['creado']) > 1: continue           # el pid ahora es de otro programa: no se toca
            if ACTUAR:
                p.nice(e['prioridad'])
                if e.get('nucleos') and hasattr(p, 'cpu_affinity'): p.cpu_affinity(e['nucleos'])
            log(f"RESTAURA {e['nombre']} (pid {pid}): quedo bajado de una sesion anterior" + ('' if ACTUAR else ' (solo observando: no se cambio)'))
        except Exception: pass
    try: os.remove(ESTADO)
    except Exception: pass

def main():
    log(f'inicio: {NUCLEOS} nucleos, ciclo {CICLO:g} s, bloqueo {N_BLOQUEO}, devolucion tras {K_DEVOLUCION} ciclos sanos')
    restaura_pendientes()
    vig = VIGILADOS; bloqueo_global = 0; avisados = set()
    try:
        while True:
            imp = importancia(); colg = colgados()
            for p in psutil.process_iter(['pid', 'name']):
                if p.pid in vig or p.pid == os.getpid(): continue
                n = (p.info['name'] or '').lower()
                if n in PROTEGIDOS or p.pid <= 4: continue
                try: vig[p.pid] = Vigilado(p)
                except Exception: pass
            for pid in list(vig):
                try: vig[pid].mide(colg)
                except Exception: vig.pop(pid)
            cpu_pc = psutil.cpu_percent(None); ram_pc = psutil.virtual_memory().percent
            presion = cpu_pc >= PRESION_CPU or ram_pc >= PRESION_RAM
            # 1) DEVOLUCION: quien vuelve a portarse bien K ciclos seguidos recupera un nivel
            for v in vig.values():
                if v.nivel == 0: continue
                v.sanos = 0 if (v.problemas() or presion) else v.sanos+1     # sano = sin fallo Y el PC ya no esta saturado
                if v.sanos >= K_DEVOLUCION*v.paciencia:
                    try: v.aplica(v.nivel-1); v.sanos = 0; v.devuelto = True; log(f'DEVUELVE {v.nombre}{' '+v.script if v.script else ''} (pid {v.p.pid}) -> nivel {v.nivel}: lleva {K_DEVOLUCION*v.paciencia*CICLO:.0f} s sano')
                    except Exception as e: log(f'no pude devolver {v.nombre}: {e}')
            # 2) UN CAMBIO A LA VEZ, respetando el bloqueo
            if bloqueo_global > 0: bloqueo_global -= 1; continue_ = True
            else: continue_ = False
            if not continue_:
                cand = []
                hay_alta = any(PESO.get(imp.get(v.script) or imp.get(v.nombre, 'normal'), 1) >= PESO['alta'] and len(v.cpu) and v.cpu[-1] > 5 for v in vig.values())
                for v in vig.values():
                    pr = v.problemas()
                    peso = PESO.get(imp.get(v.script) or imp.get(v.nombre, 'normal'), 1.0)   # importancia por programa o por script
                    # sin fallo: solo se reparte si el PC esta saturado Y hay algo importante trabajando (o este es de importancia baja)
                    if not pr and not (presion and len(v.cpu) and sum(v.cpu)/len(v.cpu) > 50 and (hay_alta or peso < 1)): continue
                    if peso >= PESO['alta']: continue                      # lo importante no se toca
                    molestia = (sum(v.cpu)/max(1, len(v.cpu)))/100+(2 if 'ventana que no responde' in pr else 0)+(1 if pr else 0)
                    cand.append((molestia/peso, v, pr or [f'el PC esta saturado (procesador {cpu_pc:.0f}%, memoria {ram_pc:.0f}%)']))
                if cand:
                    _, v, pr = max(cand, key=lambda c: c[0])
                    ventana_mal = any('no responde' in x for x in pr)
                    if v.nivel >= 1 and not presion and not ventana_mal:
                        pass      # ya esta en nivel 1 y el PC no esta saturado: bajarlo mas no ayudaria a nadie
                    elif v.nivel < 3:
                        try:
                            if v.devuelto: v.paciencia = min(64, v.paciencia*4); v.devuelto = False   # rebote: la devolucion espera 4x mas (regla PX v4)
                            v.aplica(v.nivel+1); v.sanos = 0; bloqueo_global = N_BLOQUEO
                            log(f"BAJA {v.nombre}{' '+v.script if v.script else ''} (pid {v.p.pid}) a nivel {v.nivel}: {'; '.join(pr)}" + ('' if ACTUAR else '  (solo observando: no se cambio nada)'))
                            if any('memoria creciendo' in x for x in pr) and v.p.pid not in avisados:
                                avisados.add(v.p.pid); log(f'AVISO: {v.nombre} parece tener una fuga de memoria. Bajar su prioridad no le quita memoria; si sigue creciendo, guarda tu trabajo y cierralo.')
                        except psutil.AccessDenied: log(f'sin permiso para cambiar {v.nombre}{' '+v.script if v.script else ''} (pid {v.p.pid}); se deja como esta')
                        except Exception as e: log(f'no pude cambiar {v.nombre}: {e}')
                    elif v.p.pid not in avisados and v.problemas():   # solo se avisa de FALLOS, no de un PC simplemente ocupado
                        avisados.add(v.p.pid); log(f'AVISO: {v.nombre}{' '+v.script if v.script else ''} (pid {v.p.pid}) sigue mal en el nivel maximo ({"; ".join(pr)}). Considera cerrarlo tu; la PX no cierra programas.')
            time.sleep(CICLO)
    except KeyboardInterrupt:
        pass
    finally:
        for v in vig.values():
            if v.nivel > 0:
                try: v.aplica(0); log(f'al salir: {v.nombre}{' '+v.script if v.script else ''} (pid {v.p.pid}) vuelve a como estaba')
                except Exception: pass
        guarda_estado(vig)
        log('fin')

if __name__ == '__main__': main()
