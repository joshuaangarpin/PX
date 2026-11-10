@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PX-IA: describe tu problema con palabras. Una IA local (Ollama) escribe las ecuaciones, la PX las revisa y las resuelve.
echo Ollama tiene que estar abierto.
echo.
set /p DESC=Describe el problema: 
%PY% px_ia.py "%DESC%"
echo.
pause
