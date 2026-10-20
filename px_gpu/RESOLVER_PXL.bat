@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if "%~1"=="" (echo Arrastra un archivo .pxl encima de este .bat & pause & exit /b)
%PY% px_resolver.py "%~1"
pause
