@echo off
cd /d "%~dp0"
title Juez caso largo
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% referencia_larga.py
pause
