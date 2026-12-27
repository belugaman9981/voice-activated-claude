@echo off
cd /d "%~dp0"
echo Installing what the tray icon needs...
python -m pip install pystray pillow edge-tts
echo.
echo Starting it. Look for the grey microphone circle in the ^ arrow at the bottom right.
echo The first start takes a little while to load. The icon turns grey when it is ready.
start "" pythonw "Claude Tray.pyw"
pause
