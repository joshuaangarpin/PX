@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Biblioteca de la PX
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Biblioteca de la PX: guarda lo que pongas en biblioteca\entrada y abre el catalogo.
%PY% biblioteca_px.py
pause
