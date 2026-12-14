@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA PX v4.6 en la tarjeta (paquetes de LI-1). No cierres esta ventana.
%PY% prueba_v46.py > registro_v46.txt 2>&1
set PXG_SOLO=1
%PY% px_general.py > registro_general_v46.txt 2>&1
echo LISTO >> registro_v46.txt
type registro_v46.txt
pause
