@echo off
rem Liga o servidor de OCR (placa de video). Aceita o celular no Wi-Fi de casa e pelo Tailscale (fora de casa).
rem Na primeira vez o Windows pergunta sobre o firewall: permita em "Redes privadas".
rem Para desligar, feche esta janela.
title Servidor OCR - Cronos (feche para desligar)
cd /d "%~dp0servidor-ocr"
set PYTHONIOENCODING=utf-8
".venv-cu12\Scripts\python.exe" servidor.py
pause
