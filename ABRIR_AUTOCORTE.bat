@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Criando ambiente virtual Python...
    python -m venv .venv
    .\.venv\Scripts\pip.exe install -r requirements.txt
)
echo Iniciando AutoCorte IA Studio...
.\.venv\Scripts\python.exe web_app.py
pause
