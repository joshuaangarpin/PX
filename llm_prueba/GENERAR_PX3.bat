@echo off
chcp 65001 >nul
cd /d "%~dp0"
title PX textos largos vs Ollama
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo La PX genera frases completas con los pesos reales y se compara con Ollama en el mismo momento.
echo (El bucle de noche debe estar detenido para tener la tarjeta libre.)
%PY% generar_px3.py
echo.
echo Resultado guardado en registro_generar_px.txt
pause
