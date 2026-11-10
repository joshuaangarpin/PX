@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Medir servidor PX
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Mide donde se pierde el tiempo del servidor PX. Cierra antes el bucle de noche y SERVIDOR_PX.bat.
%PY% medir_servidor_px.py
pause
