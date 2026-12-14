@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA 3 (la lanzo Claude): PX v3.9, LI-1 en la PX general y repeticion de la prueba de Ollama. No cierres esta ventana.
echo inicio %date% %time% > estado_noche3.txt
echo Liberando la tarjeta: cierro los llama-server de Ollama que quedaron abiertos de la prueba anterior...
powershell -NoProfile -Command "Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\Ollama\*' } | Measure-Object | ForEach-Object { 'llama-server de Ollama abiertos: ' + $_.Count }" >> estado_noche3.txt
powershell -NoProfile -Command "Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\Ollama\*' } | Stop-Process -Force"
timeout /t 5 /nobreak >nul
nvidia-smi --query-gpu=memory.used,memory.total --format=csv >> estado_noche3.txt 2>&1
cd ..
set PX_SOLO=1
set PX_B=1,64,8192,32768,131072
set PX_TOLS=1e-3,1e-5,1e-6,1e-7,1e-9
if exist px_v39_res.csv move /y px_v39_res.csv px_v39_res_anterior.csv >nul
%PY% px_v39.py > noche\registro_v39.txt 2>&1
move /y px_v39_res.csv noche\res_v39.csv >nul
echo v39_fin %date% %time% >> noche\estado_noche3.txt
cd general
for %%T in (1e-4 1e-6 1e-8) do %PY% px_resolver.py ejemplos\li1.pxl %%T 20000 >> ..\noche\registro_li1.txt 2>&1
for %%T in (1e-4 1e-6 1e-8) do %PY% px_resolver.py ejemplos\li1.pxl %%T 20000 >> ..\noche\registro_li1.txt 2>&1
cd ..\noche
echo li1_fin %date% %time% >> estado_noche3.txt
%PY% px_ollama.py > registro_ollama3.txt 2>&1
echo LISTO %date% %time% >> estado_noche3.txt
