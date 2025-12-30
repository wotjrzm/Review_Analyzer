@echo off
cd /d "%~dp0"
echo Starting Review Analyzer...
if not exist "review_analyzer\Scripts\activate.bat" (
    echo Virtual environment not found! Please create it first.
    pause
    exit /b
)
call review_analyzer\Scripts\activate
python -m streamlit run app.py
pause
