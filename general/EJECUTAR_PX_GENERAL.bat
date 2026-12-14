@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === PX v4.4 GENERAL (motor Radau, prueba por coste, paso inicial): prueba en la tarjeta NVIDIA ===
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version || (echo No encuentro Python. Instala Python 3.12 desde python.org marcando "Add to PATH" & pause & exit /b)
echo Instalando/comprobando numpy, scipy y CuPy (solo la primera vez tarda)...
%PY% -m pip install --quiet --upgrade numpy scipy "cupy-cuda12x[ctk]"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > info_tarjeta.txt 2>&1
type info_tarjeta.txt
echo Corriendo la prueba (puede tardar 15-40 minutos)...
%PY% px_general.py > registro_general.txt 2>&1
type registro_general.txt
echo.
echo LISTO. Resultados en pxg_res.csv y registro_general.txt. Avisale a Claude.
pause
