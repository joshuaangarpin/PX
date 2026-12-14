@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === PX-EQUILIBRIO: modo OBSERVAR (no cambia nada, solo anota lo que haria) ===
echo Para que actue de verdad, usa PX_EQUILIBRIO_ACTUAR.bat
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m pip install --quiet psutil
%PY% px_equilibrio.py
pause
