"""MONITOR PX: registra cada 2 segundos como se reparten la tarjeta y el procesador TODOS los programas que usan la GPU.
Escribe monitor_px.csv con una fila por programa y momento:
  hora, segundos, pid, programa, script, vram_MB, gpu_uso_%, cpu_%, ram_MB
y filas 'TOTAL' con el estado global de la tarjeta (uso, memoria, temperatura, consumo, reloj).
En Windows la memoria por programa se lee de los contadores de Windows ('GPU Process Memory'), porque nvidia-smi
no la da en modo WDDM. Para parar: cerrar la ventana o Ctrl+C."""
import subprocess, time, csv, os, sys, datetime, re, json
try:
    import psutil
except ImportError:
    subprocess.call([sys.executable, '-m', 'pip', 'install', '--quiet', 'psutil']); import psutil

INTERVALO = 2.0
SALIDA = 'monitor_px.csv'

def gpu_global():
    q = 'utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm'
    try:
        s = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout.strip().split('\n')[0]
        return [x.strip() for x in s.split(',')]
    except Exception:
        return ['']*6

PS = r"""
$c = Get-Counter -ErrorAction SilentlyContinue -Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Engine(*engtype_Compute*)\Utilization Percentage','\GPU Engine(*engtype_3D*)\Utilization Percentage'
$c.CounterSamples | ForEach-Object { "$($_.Path)|$($_.CookedValue)" }
"""
def gpu_por_proceso():
    """devuelve {pid: [vram_MB, gpu_uso_%]}"""
    out = {}
    if os.name == 'nt':
        try:
            s = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, text=True, timeout=15).stdout
        except Exception:
            return out
        for linea in s.splitlines():
            if '|' not in linea: continue
            ruta, val = linea.rsplit('|', 1)
            m = re.search(r'pid_(\d+)', ruta)
            if not m: continue
            pid = int(m.group(1)); v = float(val.replace(',', '.') or 0)
            d = out.setdefault(pid, [0.0, 0.0])
            if 'dedicated usage' in ruta.lower(): d[0] += v/2**20
            else: d[1] += v
    else:
        try:
            s = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10).stdout
            for linea in s.splitlines():
                p, mem = [x.strip() for x in linea.split(',')]
                out[int(p)] = [float(mem) if mem.replace('.', '').isdigit() else 0.0, 0.0]
        except Exception:
            pass
    return out

def script_de(p):
    try:
        cmd = p.cmdline()
        for c in cmd:
            if c.endswith('.py'): return os.path.basename(c)
        return os.path.basename(cmd[0]) if cmd else p.name()
    except Exception:
        return '?'

def main():
    nuevo = not os.path.exists(SALIDA)
    f = open(SALIDA, 'a', newline=''); w = csv.writer(f)
    if nuevo:
        w.writerow(['hora', 'segundos', 'pid', 'programa', 'script', 'vram_MB', 'gpu_uso_%', 'cpu_%', 'ram_MB',
                    'gpu_total_uso_%', 'gpu_total_mem_MB', 'gpu_mem_total_MB', 'temp_C', 'potencia_W', 'reloj_MHz'])
    t0 = time.time(); procs = {}
    print('Monitor PX corriendo. Escribe en', os.path.abspath(SALIDA), '- cierra la ventana para parar.', flush=True)
    while True:
        ahora = time.time(); hora = datetime.datetime.now().strftime('%H:%M:%S')
        g = gpu_global(); pp = gpu_por_proceso()
        # procesos de interes: los que usan la tarjeta + todos los python
        pids = set(pp)
        for p in psutil.process_iter(['pid', 'name']):
            if (p.info['name'] or '').lower().startswith('python'): pids.add(p.info['pid'])
        for pid in pids:
            try:
                p = procs.get(pid) or psutil.Process(pid)
                if pid not in procs: p.cpu_percent(None); procs[pid] = p
                cpu = p.cpu_percent(None); ram = p.memory_info().rss/2**20
                vram, uso = pp.get(pid, [0.0, 0.0])
                if vram < 1 and uso < .5 and cpu < 1 and not p.name().lower().startswith('python'): continue
                w.writerow([hora, f'{ahora-t0:.1f}', pid, p.name(), script_de(p), f'{vram:.0f}', f'{uso:.1f}', f'{cpu:.0f}', f'{ram:.0f}', *['']*6])
            except Exception:
                procs.pop(pid, None)
        w.writerow([hora, f'{ahora-t0:.1f}', 0, 'TOTAL', '', '', '', f'{psutil.cpu_percent(None):.0f}',
                    f'{psutil.virtual_memory().used/2**20:.0f}', *g])
        f.flush()
        time.sleep(max(0.0, INTERVALO-(time.time()-ahora)))

if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: pass
