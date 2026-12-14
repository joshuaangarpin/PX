@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBAS DE LA NOCHE (las lanzo Claude). Se corren EN FILA. No cierres esta ventana.
echo inicio %date% %time% > estado_noche.txt
cd ..
if exist px_v38_res.csv move /y px_v38_res.csv px_v38_res_anterior.csv >nul
%PY% px_v38.py > registro_v38_limpio.txt 2>&1
copy /y px_v38_res.csv noche\px_v38_res_limpio.csv >nul
cd noche
echo v38_fin %date% %time% >> estado_noche.txt
%PY% px_rns.py > registro_rns.txt 2>&1
echo rns_fin %date% %time% >> estado_noche.txt
%PY% px_ollama.py > registro_ollama.txt 2>&1
echo ollama_fin %date% %time% >> estado_noche.txt
echo LISTO >> estado_noche.txt
