@echo off
rem Instala o servidor de OCR do Cronos (so precisa rodar uma vez). Precisa de internet.
rem Com placa NVIDIA usa CUDA (requirements.txt); sem ela, a placa de video pelo DirectML (Intel, AMD;
rem requirements-dml.txt) ou o processador. Os dois onnxruntime nao cabem juntos: tira o outro antes.
rem O ambiente se chama .venv-cu12 nos dois casos (e o que os Ligar-*.bat abrem).
rem Baixa: Python (se faltar), as bibliotecas (uns 3 GB com NVIDIA, 1 GB sem) e os modelos (uns 330 MB).
title Instalando o servidor OCR - Cronos
cd /d "%~dp0servidor-ocr"

set REQ=requirements.txt
set OUTRO=onnxruntime-directml
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  set REQ=requirements-dml.txt
  set OUTRO=onnxruntime-gpu
  echo.
  echo  Nao achei placa NVIDIA: o servidor vai usar a placa de video pelo DirectML ^(Intel, AMD^)
  echo  ou, sem placa, o processador. Funciona, so fica mais lento que com NVIDIA.
  echo.
)

set PY=
where py >nul 2>nul && py -3.13 --version >nul 2>nul && set PY=py -3.13
if not defined PY (
  echo Instalando o Python 3.13...
  winget install -e --id Python.Python.3.13 --scope user --silent --accept-package-agreements --accept-source-agreements
  set PY=py -3.13
)

if not exist ".venv-cu12\Scripts\python.exe" (
  echo Criando o ambiente do servidor...
  %PY% -m venv .venv-cu12 || goto erro
)
echo Instalando as bibliotecas (demora alguns minutos na primeira vez)...
".venv-cu12\Scripts\python.exe" -m pip install --upgrade pip -q
".venv-cu12\Scripts\python.exe" -m pip uninstall -y -q %OUTRO% >nul 2>nul
".venv-cu12\Scripts\python.exe" -m pip install -r %REQ% || goto erro

echo Baixando os modelos e o cloudflared (acesso de fora de casa)...
".venv-cu12\Scripts\python.exe" baixar_modelos.py || goto erro

echo.
echo  Pronto! Agora abra "Ligar-Servidor-OCR.bat".
echo  Na primeira vez o Windows pergunta sobre o firewall: permita em "Redes privadas".
echo  No app: Configuracoes ^> Traducao ^> OCR = Servidor no PC ^> "Procurar servidor no Wi-Fi" e a senha.
echo.
pause
exit /b 0

:erro
echo.
echo  Algo deu errado (veja a mensagem acima). Confira a internet e rode de novo: ele continua de onde parou.
pause
exit /b 1
