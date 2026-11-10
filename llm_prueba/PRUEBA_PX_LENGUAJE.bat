@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo PRUEBA: la PX con una pieza de IA de lenguaje. Tarda unos minutos. No cierres esta ventana.
(
echo ===== 1. Pieza MLP: forma comun contra forma PX =====
%PY% prueba_bloque_mlp.py
echo.
echo ===== 2. Referencia: Ollama con el modelo completo =====
where ollama >nul 2>nul && (ollama pull qwen2.5:1.5b && %PY% medir_ollama.py) || echo Ollama no esta en el PATH: esta parte se salta.
) > registro_px_lenguaje.txt 2>&1
echo LISTO >> registro_px_lenguaje.txt
type registro_px_lenguaje.txt
pause
