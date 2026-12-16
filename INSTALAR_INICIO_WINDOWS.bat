@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "VBS=%STARTUP%\AutoCorteIA_Piloto.vbs"
(
echo Set WshShell = CreateObject("WScript.Shell"^)
echo WshShell.CurrentDirectory = "%~dp0"
echo WshShell.Run """%~dp0.venv\Scripts\pythonw.exe"" ""%~dp0scheduler_daemon.py""", 0, False
) > "%VBS%"
echo Piloto Automatico instalado na inicializacao do Windows!
echo Local: %VBS%
pause
