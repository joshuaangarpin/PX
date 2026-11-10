@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Medir Ollama
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Midiendo Ollama con la tarjeta libre...
(echo == %date% %time% ==
%PY% medir_ollama.py) >> registro_ollama_repetido.txt 2>&1
type registro_ollama_repetido.txt
