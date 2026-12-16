@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Iniciando Piloto Automatico do AutoCorte IA Studio...
.\.venv\Scripts\python.exe scheduler_daemon.py
pause
