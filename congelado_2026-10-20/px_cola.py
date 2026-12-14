"""PX-COLA: pone en FILA los trabajos que usan la tarjeta, en vez de correrlos a la vez.
Medido en tu RTX 4050 (19 oct 2026, monitor_px.csv): tres PX a la vez tardaron 70 min con la tarjeta al 100 % y casi sin memoria;
las mismas pruebas, cada una sola, fueron entre 1,6 y 15 veces mas rapidas. En fila se termina antes.

Uso:  python px_cola.py cola.txt
      cola.txt: un trabajo por linea (un .bat o un comando). Las lineas que empiezan con # se ignoran.
Antes de lanzar cada trabajo mira si OTRO programa esta usando mucho la tarjeta; si es asi, espera (hasta 30 min) a que se libere.
Registro: px_cola.log (hora de inicio, fin, duracion y resultado de cada trabajo)."""
import os, sys, time, subprocess, datetime

ESPERA_MAX = 30*60          # segundos que espera como maximo a que la tarjeta se libere
OCUPADA = 50                # % de uso de la tarjeta a partir del cual se considera ocupada por otro

def log(msg):
    linea = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(linea, flush=True)
    with open('px_cola.log', 'a', encoding='utf-8') as f: f.write(linea+'\n')

def uso_tarjeta():
    """% de uso de la tarjeta (None si no hay nvidia-smi)"""
    try:
        s = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout.strip().split('\n')[0]
        return float(s)
    except Exception:
        return None

def espera_tarjeta_libre():
    t0 = time.time(); avisado = False
    while time.time()-t0 < ESPERA_MAX:
        u = [uso_tarjeta() for _ in range(3) if not time.sleep(1)]
        if any(x is None for x in u) or min(u) < OCUPADA: return True
        if not avisado: log(f'la tarjeta esta ocupada por otro programa ({min(u):.0f}% o mas); espero...'); avisado = True
        time.sleep(10)
    log('la tarjeta siguio ocupada 30 min; lanzo de todos modos'); return False

def main():
    if len(sys.argv) < 2: print(__doc__); return
    trabajos = [l.strip() for l in open(sys.argv[1], encoding='utf-8') if l.strip() and not l.strip().startswith('#')]
    log(f'cola con {len(trabajos)} trabajos, en fila')
    total = time.time()
    for i, tr in enumerate(trabajos, 1):
        espera_tarjeta_libre()
        log(f'[{i}/{len(trabajos)}] empieza: {tr}')
        t0 = time.time()
        cmd = ['cmd', '/c', tr] if os.name == 'nt' else ['bash', '-c', tr]
        r = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(tr)) if os.path.exists(tr) else None, stdin=subprocess.DEVNULL)
        log(f'[{i}/{len(trabajos)}] termina: {tr} | {time.time()-t0:.0f} s | codigo {r.returncode}')
    log(f'cola terminada en {time.time()-total:.0f} s')

if __name__ == '__main__': main()
