@echo off
echo Starting AION Operating Layer...
set PYTHONPATH=src
.venv\Scripts\python.exe -u -m aion.main
pause
