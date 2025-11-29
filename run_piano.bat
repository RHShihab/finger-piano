@echo off
REM run_piano.bat - Launch the finger-piano app using the project's venv Python
REM Usage: double-click this file or run from cmd.exe in the project folder.

SET VENV_PYTHON=%~dp0\.venv\Scripts\python.exe
SET MAIN_SCRIPT=%~dp0\main.py

nIF EXIST "%VENV_PYTHON%" (
    echo Running finger-piano with venv Python: "%VENV_PYTHON%"
    "%VENV_PYTHON%" "%MAIN_SCRIPT%"
) ELSE (
    echo Venv Python not found at: "%VENV_PYTHON%"
    echo You can activate your venv and run main.py manually, or edit this .bat to point to your Python.
    pause
)
