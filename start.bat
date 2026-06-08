@echo off
title Counterfeit Guard
echo ========================================
echo   Counterfeit Guard v1.0.0
echo   Deepfake Detection Desktop App
echo ========================================
echo.
echo Starting Counterfeit Guard...
echo Backend + Frontend on http://127.0.0.1:8899

cd /d \"%~dp0\"
start \"CG\" /MIN cmd /c \"cd /d %~dp0 && python -m uvicorn serving.app:app --host 127.0.0.1 --port 8899 --no-server-header\"

echo Waiting for server to start (models loading)...
timeout /t 10 /nobreak >nul

echo Opening browser...
start http://127.0.0.1:8899

echo.
echo ========================================
echo   Counterfeit Guard is running!
echo   Open: http://127.0.0.1:8899
echo   Close this window to stop.
echo ========================================
pause
