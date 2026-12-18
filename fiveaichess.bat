@echo off
cd /d "%~dp0"
set FIVEAICHESS_TIME_DYNAMIC=1
set FIVEAICHESS_ZOEK_SNEL=1
"%~dp0.venv\Scripts\python.exe" -m fiveaichess.engines.example_engine
