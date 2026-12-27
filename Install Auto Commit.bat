@echo off
rem Makes the auto-commit helper start by itself, hidden, every time you sign in to Windows.
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "LAUNCHER=%STARTUP%\Auto Commit for Claude.vbs"
> "%LAUNCHER%" echo Set s = CreateObject("WScript.Shell")
>> "%LAUNCHER%" echo s.CurrentDirectory = "%~dp0"
>> "%LAUNCHER%" echo s.Run "pythonw auto_commit.py", 0, False
wscript "%LAUNCHER%"
echo.
echo Done. Auto-commit is running now and will start every time you sign in.
echo To remove it, delete "Auto Commit for Claude.vbs" from:
echo   %STARTUP%
pause
