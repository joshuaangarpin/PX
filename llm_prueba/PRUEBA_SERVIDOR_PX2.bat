@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Prueba servidor PX2 (herramientas) vs Ollama
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% prueba_servidor_px2.py
pause
