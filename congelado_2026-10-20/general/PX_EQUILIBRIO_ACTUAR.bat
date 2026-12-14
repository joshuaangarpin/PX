@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === PX-EQUILIBRIO: modo ACTUAR (cambia prioridades; al cerrar devuelve todo) ===
echo Cierra con Ctrl+C para que devuelva todo como estaba.
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m pip install --quiet psutil
%PY% px_equilibrio.py --actuar
pause
