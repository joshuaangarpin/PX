@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA PX general v4.5 en la tarjeta (la preparo Claude). No cierres esta ventana. Tarda unos minutos.
echo inicio %date% %time% > estado_v45.txt
for %%T in (1e-4 1e-6 1e-8) do %PY% px_resolver.py ejemplos\li1.pxl %%T 20000 >> registro_li1_v45.txt 2>&1
for %%T in (1e-4 1e-6 1e-8) do %PY% px_resolver.py ejemplos\li1.pxl %%T 20000 >> registro_li1_v45.txt 2>&1
set PXG_SOLO=1
%PY% px_general.py > registro_general_v45.txt 2>&1
%PY% px_general.py > registro_general_v45_r2.txt 2>&1
echo LISTO %date% %time% >> estado_v45.txt
