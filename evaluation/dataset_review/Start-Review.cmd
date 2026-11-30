@echo off
setlocal
cd /d "%~dp0..\.."
python -m evaluation.dataset_review
if errorlevel 1 pause
