@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === PX-GPU v3.8: prueba en la tarjeta NVIDIA ===
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version || (echo No encuentro Python. Instala Python 3.12 desde python.org marcando "Add to PATH" & pause & exit /b)
echo Instalando/comprobando numpy, scipy y CuPy (solo la primera vez tarda)...
%PY% -m pip install --quiet --upgrade numpy scipy "cupy-cuda12x[ctk]" ziglang
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > info_tarjeta.txt 2>&1
type info_tarjeta.txt
echo Corriendo la prueba (puede tardar 30-50 minutos)...
%PY% px_v38.py > registro_v38.txt 2>&1
type registro_v38.txt
echo.
echo LISTO. Resultados en px_v38_res.csv y registro_v38.txt. Avisale a Claude.
pause
