@echo off
cd /d "%~dp0"
title Prueba generar PX
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% prueba_generar2.py
pause
