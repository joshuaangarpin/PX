@echo off
chcp 65001 >nul
cd /d "%~dp0"
title PX dibujo
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Plugin de dibujo de la PX: la PX calcula, el plugin dibuja. Arrastra un .pxl encima, o doble clic para el ejemplo de la caida con aire.
%PY% dibujar_pxl.py %1
pause
