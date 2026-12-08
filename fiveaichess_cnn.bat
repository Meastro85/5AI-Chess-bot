@echo off
cd /d "%~dp0"
rem middenspel: config-gewichten (v0) + cnn v2 als evaluatie in elk blad (ticket 13 fase 2b)
set FIVEAICHESS_MG_WEIGHTS=geen
set FIVEAICHESS_MG_CNN=data\gewichten\mg_cnn_v2.json
set FIVEAICHESS_MG_CNN_EVAL=1
"%~dp0.venv\Scripts\python.exe" -m fiveaichess.engines.example_engine
