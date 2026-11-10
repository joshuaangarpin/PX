@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Revisor Ollama PX-IA (cada 10 min)
rem Modelo de Ollama que revisa. Puedes cambiarlo por uno mas grande que tengas (ver lista abajo).
set MODELO=qwen3:4b-instruct
set MINUTOS=10
echo Modelos de Ollama instalados:
ollama list
echo.
python revisor_ollama.py
pause
