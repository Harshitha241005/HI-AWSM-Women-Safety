@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title HI-AWSM setup
echo ==============================================================
echo   HI-AWSM - Smart Women Safety Intelligence System : SETUP
echo ==============================================================
echo.
rem ---- 1. find a suitable Python (3.9 or newer); the Windows "py" launcher is tried first
set "PY="
for %%V in (3.12 3.11 3.10 3.13 3.9) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info>=(3,9) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3.9 or newer was not found.
  echo         Install Python 3.12 from https://www.python.org/downloads/windows/
  echo         and tick "Add python.exe to PATH" in the installer, then run setup.bat again.
  pause
  exit /b 1
)
echo [1/6] Using Python: %PY%
%PY% --version
echo.
rem ---- 2. virtual environment (an old one made with a different Python is recreated)
if exist "venv\Scripts\python.exe" (
  venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info>=(3,9) else 1)" >nul 2>&1 || (
    echo [2/6] Existing virtual environment uses an old Python - recreating it ...
    rmdir /s /q venv
  )
)
if not exist "venv\Scripts\python.exe" (
  echo [2/6] Creating virtual environment ...
  %PY% -m venv venv
  if errorlevel 1 ( echo [ERROR] Could not create the virtual environment. & pause & exit /b 1 )
) else (
  echo [2/6] Virtual environment already exists.
)
rem ---- 3. dependencies
echo [3/6] Installing required packages - a few minutes the first time - ...
venv\Scripts\python.exe -m pip install --upgrade pip >nul
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Installing the required packages failed. Check your internet connection and run setup.bat again.
  pause
  exit /b 1
)
echo        Trying the optional XGBoost library - the app also works without it - ...
venv\Scripts\python.exe -m pip install -r requirements-optional.txt >nul 2>&1
if errorlevel 1 ( echo        XGBoost could not be installed - scikit-learn gradient boosting will be used instead. ) else ( echo        XGBoost installed. )
rem ---- 4. folders and configuration
echo [4/6] Creating folders and configuration ...
for %%D in (database uploads reports trained_models data instance) do if not exist "%%D" mkdir "%%D"
if not exist ".env" copy /y ".env.example" ".env" >nul
rem ---- 5. database, demonstration dataset and first model training
echo [5/6] Preparing the database, the SYNTHETIC demonstration dataset and training the models - 1 to 3 minutes - ...
venv\Scripts\python.exe -m services.training_service --bootstrap
if errorlevel 1 (
  echo [ERROR] The first-run preparation failed. Read the message above.
  pause
  exit /b 1
)
echo.
echo [6/6] Setup finished successfully.
echo.
echo   Next: double-click run.bat  or type run.bat in the VS Code terminal.
echo.
pause
