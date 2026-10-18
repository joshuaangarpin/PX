@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === PX-CUDA v2: prueba en la tarjeta NVIDIA ===
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version || (echo No encuentro Python. Instala Python 3.12 desde python.org marcando "Add to PATH" & pause & exit /b)
echo Instalando/comprobando numpy, scipy y CuPy (solo la primera vez tarda)...
%PY% -m pip install --quiet --upgrade numpy scipy "cupy-cuda12x[ctk]"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > info_tarjeta.txt 2>&1
type info_tarjeta.txt
echo Corriendo la prueba (puede tardar 10-30 minutos)...
%PY% px_cuda.py > registro_cuda.txt 2>&1
type registro_cuda.txt
echo.
echo LISTO. Resultados en px_cuda_res.csv y registro_cuda.txt. Avisale a Claude.
pause
