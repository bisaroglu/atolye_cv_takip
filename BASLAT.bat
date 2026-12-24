@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Atolye CV Takip
if not exist takip.py (
  echo Once zip dosyasini bir klasore cikarin: sag tik, "Tumunu ayikla".
  pause
  exit /b 1
)
set PY=py
where py >nul 2>nul || set PY=python
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python bulunamadi. python.org adresinden Python 3.13 kurun, "Add python.exe to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)
%PY% -c "import cv2, numpy, PIL, tkinter" >nul 2>nul
if errorlevel 1 (
  echo Ilk acilis: gerekli paketler indiriliyor. Internet gerekir.
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Paketler kurulamadi. Internet baglantisini kontrol edin.
    pause
    exit /b 1
  )
)
:menu
echo.
echo   1  Ornek videoyu izle (kamera gerekmez)
echo   2  Pano kurulumu
echo   3  Canli takip
echo   4  Bugunun ozeti
echo   5  Cikis
echo.
set SEC=
set /p SEC=Secim: 
if "%SEC%"=="1" %PY% takip.py ornek
if "%SEC%"=="2" %PY% kur.py
if "%SEC%"=="3" %PY% takip.py
if "%SEC%"=="4" %PY% ozet.py
if "%SEC%"=="5" exit /b 0
goto menu
