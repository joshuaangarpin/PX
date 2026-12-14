@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo COMPARACION LI-1 y LI-2 en la PX. No cierres esta ventana.
(
echo ===== LI-1 =====
%PY% ..\px_resolver.py ..\ejemplos\li1.pxl 1e-8
echo ===== LI-2 =====
%PY% ..\px_resolver.py li2_caida.pxl 1e-8
echo ===== PREGUNTAS =====
%PY% revisar_li1_li2.py
) > registro_li1_li2.txt 2>&1
echo LISTO >> registro_li1_li2.txt
type registro_li1_li2.txt
pause
