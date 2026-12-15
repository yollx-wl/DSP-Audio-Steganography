@echo off
REM Builds dist\AudioStego\AudioStego.exe (standalone, no Python needed on the target PC)
python -m PyInstaller --noconfirm --windowed --name AudioStego ^
  --exclude-module matplotlib ^
  --collect-all miniaudio --collect-all lameenc --hidden-import _cffi_backend --collect-binaries cffi ^
  app.py
if errorlevel 1 exit /b 1
xcopy /E /I /Y samples dist\AudioStego\samples >nul
copy /Y README.md dist\AudioStego\ >nul
echo.
echo Done: dist\AudioStego\AudioStego.exe
