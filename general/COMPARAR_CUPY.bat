@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo COMPARACION PX contra CuPy y SciPy. Tarda unos minutos. No cierres esta ventana.
%PY% comparar_cupy.py > registro_comparacion.txt 2>&1
echo LISTO >> registro_comparacion.txt
type registro_comparacion.txt
pause
