@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
set N=%1
if "%N%"=="" set N=1000
echo AUTOAJUSTE DE LA PX: %N% pruebas. Muestra el tiempo de cada prueba y cuanto falta. No cierres esta ventana.
echo Inicio: %date% %time% > registro_autoajuste.txt
%PY% autoajuste_noche.py %N% >> registro_autoajuste.txt 2>&1
echo Fin: %date% %time% >> registro_autoajuste.txt
echo LISTO >> registro_autoajuste.txt
type autoajuste_resumen.txt
pause
