@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment .venv tidak ditemukan.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "garden_gpu.py" %*
if errorlevel 1 (
    echo.
    echo Terjadi error saat menjalankan versi GPU.
    pause
)
