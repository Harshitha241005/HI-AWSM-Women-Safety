@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title HI-AWSM server
if not exist "venv\Scripts\python.exe" (
  echo [ERROR] The virtual environment was not found. Run setup.bat first.
  pause
  exit /b 1
)
for %%F in (app.py config.py models.py launcher.py security.py) do (
  if not exist "%%F" (
    echo [ERROR] Required file %%F is missing. Extract the complete ZIP again.
    pause
    exit /b 1
  )
)
if not exist "database" mkdir database
if not exist "uploads" mkdir uploads
if not exist "reports" mkdir reports
if not exist "trained_models" mkdir trained_models
if not exist ".env" if exist ".env.example" copy /y ".env.example" ".env" >nul
rem ---- first-time models (setup.bat normally did this already)
if not exist "trained_models\meta.joblib" (
  echo The prediction models are not trained yet - training them now - 1 to 3 minutes - ...
  venv\Scripts\python.exe -m services.training_service --bootstrap
  if errorlevel 1 ( echo [ERROR] Training failed. Read the message above. & pause & exit /b 1 )
)
echo Starting HI-AWSM ... the browser opens automatically: Microsoft Edge, or Google Chrome if Edge is missing.
venv\Scripts\python.exe launcher.py
echo.
echo The server has stopped.
pause
