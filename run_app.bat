@echo off
echo ====================================================
echo Starting BDIS-Core: Business Decision Intelligence
echo ====================================================
cd /d "%~dp0"
streamlit run app.py
pause
