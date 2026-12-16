@echo off
chcp 65001 >nul
set "VBS=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\AutoCorteIA_Piloto.vbs"
if exist "%VBS%" (
    del "%VBS%"
    echo Piloto Automatico removido da inicializacao do Windows!
) else (
    echo O Piloto Automatico nao estava instalado na inicializacao.
)
pause
