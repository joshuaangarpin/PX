@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA 4 BITS. No cierres esta ventana.
(
echo ===== Pieza MLP con 4 bits - forma PX =====
%PY% prueba_bloque_mlp_q4.py
echo.
echo ===== Pieza MLP con 4 bits - forma PX v2 =====
%PY% prueba_bloque_mlp_q4b.py
echo.
echo ===== Pieza MLP con 4 bits - forma PX v2, 8 bloques distintos =====
%PY% prueba_bloque_mlp_q4c.py
echo.
echo ===== Pieza MLP con 16 bits - para comparar =====
%PY% prueba_bloque_mlp.py
) > registro_4bits.txt 2>&1
echo LISTO >> registro_4bits.txt
type registro_4bits.txt
pause
