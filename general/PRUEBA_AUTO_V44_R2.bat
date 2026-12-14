@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA AUTOMATICA PX v4.4, SEGUNDA corrida con memoria (la lanzo Claude). No cierres esta ventana: se cierra sola al terminar.
echo inicio %date% %time% > auto_estado_r2.txt
%PY% px_general.py > registro_general_v44_r2.txt 2>&1
echo general_fin %date% %time% >> auto_estado_r2.txt
%PY% px_c.py > registro_c_v44_r2.txt 2>&1
echo c_fin %date% %time% >> auto_estado_r2.txt
echo LISTO >> auto_estado_r2.txt
