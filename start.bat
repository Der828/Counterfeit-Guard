@echo off
title Counterfeit Guard
echo ========================================
echo   Counterfeit Guard - Desktop App
echo ========================================
echo.
echo Starting backend (FastAPI on port 8899)...
start "CG-Backend" /MIN cmd /c "cd /d D:\??\Counterfeit Guard && python -m uvicorn serving.app:app --host 127.0.0.1 --port 8899 --no-server-header"

echo Waiting for backend...
timeout /t 8 /nobreak >nul

echo Starting frontend (Vite on port 5173)...
start "CG-Frontend" /MIN cmd /c "cd /d D:\??\Counterfeit Guard\frontend && npx vite --host 127.0.0.1 --port 5173"

timeout /t 4 /nobreak >nul

echo.
echo Opening browser...
start http://127.0.0.1:5173

echo.
echo ========================================
echo   Counterfeit Guard is running!
echo   Frontend: http://127.0.0.1:5173
echo   Backend:  http://127.0.0.1:8899
echo   Close this window to stop the app.
echo ========================================
pause