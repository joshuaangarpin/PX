@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo BARRIDO DE 36 VARIANTES DE 4 BITS. Tarda unos minutos. No cierres esta ventana.
(
echo ===== Prueba honesta de la v2 - 8 bloques distintos =====
%PY% prueba_bloque_mlp_q4c.py
echo.
echo ===== Barrido de 36 variantes =====
%PY% barrido_q4.py
) > registro_barrido.txt 2>&1
echo LISTO >> registro_barrido.txt
type registro_barrido.txt
pause
