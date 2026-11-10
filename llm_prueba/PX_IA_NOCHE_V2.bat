@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
set LIMITE_MB=10000
set PARTE_MB=20
set LIMITE_HORAS=10
set PAUSA_S=15
echo PX-IA DE NOCHE v2: rondas en bucle. Resultados en la carpeta "resultados". Para detenerla: crea un archivo PARAR.txt aqui o cierra la ventana.
:otra
if exist PARAR.txt goto fin
%PY% px_ia_noche_v2.py
if errorlevel 3 goto fin
echo Hubo un error (ver resultados\ERRORES.txt). Reintento en 60 segundos...
timeout /t 60 /nobreak >nul
goto otra
:fin
echo LISTO. Revisa resultados\ESTADO_ACTUAL.txt y resultados\INDICE.txt
pause
