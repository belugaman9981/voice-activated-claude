@echo off
cd /d "%~dp0"
echo Getting ngrok...
python -m pip install --quiet --disable-pip-version-check ngrok
python hey_claude.py --alexa
pause
