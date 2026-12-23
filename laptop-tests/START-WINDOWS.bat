@echo off
title InvisiSpeech tests
cd /d "%~dp0"
if exist laptop-tests\setup.ps1 cd laptop-tests
if not exist setup.ps1 (
  echo.
  echo Please unzip the whole folder first: right-click the zip file, choose "Extract All",
  echo then open the new folder and start this file again.
  echo.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1
echo.
pause
