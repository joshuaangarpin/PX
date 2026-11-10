@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Servidor PX2 (puerto 11435, con herramientas)
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Servidor PX2: la PX-IA con herramientas (tools), en http://127.0.0.1:11435
echo (Detener el bucle de noche mientras se usa: comparten la tarjeta.)
%PY% servidor_px2.py
pause
