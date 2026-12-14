@echo off
REM ONE COMMAND FOR WINDOWS:  double-click this file  (or type  run.bat  in a terminal)
REM It installs Python if missing, creates the environment, installs the packages,
REM runs both tasks and opens the application in the browser.
setlocal
cd /d "%~dp0"
title Fremont Bridge - setup and run

set "PYCMD="
set "PYARG="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul && set "PYCMD=py" && set "PYARG=-3"
if not defined PYCMD python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul && set "PYCMD=python"
if defined PYCMD goto have_python

echo [0/3] Python was not found - installing Python 3.12 automatically ...
winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PYCMD=%LocalAppData%\Programs\Python\Python312\python.exe"
if defined PYCMD goto have_python
echo.
echo Could not install Python automatically.
echo Install Python 3.12 from https://www.python.org/downloads/ and tick "Add Python to PATH",
echo then run this file again.
pause
exit /b 1

:have_python
if exist ".venv\Scripts\python.exe" goto have_venv
echo [1/3] Creating Python environment ...
"%PYCMD%" %PYARG% -m venv .venv
if exist ".venv\Scripts\python.exe" goto have_venv
echo Failed to create the Python environment.
pause
exit /b 1

:have_venv
echo [2/3] Installing packages - the first run takes a few minutes ...
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto pip_failed

echo [3/3] Running the analysis and starting the application ...
".venv\Scripts\python.exe" main.py %*
pause
exit /b 0

:pip_failed
echo Package installation failed - check the internet connection and run this file again.
pause
exit /b 1
