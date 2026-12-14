@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === MONITOR PX: como se reparten la tarjeta los programas ===
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m pip install --quiet psutil
%PY% monitor_px.py
pause
