@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo === PX-COLA: corre en FILA los trabajos de cola.txt (mas rapido que a la vez, medido) ===
%PY% px_cola.py cola.txt
pause
