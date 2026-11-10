@echo off
chcp 65001 >nul
cd /d "%~dp0"
title PX - referencia con pesos reales
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Cuenta completa de qwen2.5:1.5b con los pesos reales, comparada con Ollama.
echo Corre en el procesador: no molesta al bucle de la tarjeta. Tarda unos minutos.
echo.
%PY% comparar_ollama.py
echo.
echo Resultado guardado en registro_pesos_reales.txt
pause
