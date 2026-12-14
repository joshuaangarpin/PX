@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA 2 DE LA NOCHE (la lanzo Claude): 7 cifras contra 16 cifras con bucle en la tarjeta. No cierres esta ventana.
echo inicio %date% %time% > estado_noche2.txt
cd ..
set PX_SOLO=1
set PX_B=8192,32768,131072
set PX_TOLS=1e-6,1e-7
if exist px_v38_res.csv move /y px_v38_res.csv px_v38_res_anterior2.csv >nul
%PY% px_v38.py > noche\registro_f32_normal.txt 2>&1
move /y px_v38_res.csv noche\res_f32_normal.csv >nul
set PX_MIN_F32=1e-5
%PY% px_v38.py > noche\registro_f64_forzado.txt 2>&1
move /y px_v38_res.csv noche\res_f64_forzado.csv >nul
cd noche
echo fin %date% %time% >> estado_noche2.txt
%PY% px_ollama.py > registro_ollama2.txt 2>&1
echo ollama2_fin %date% %time% >> estado_noche2.txt
echo LISTO >> estado_noche2.txt
