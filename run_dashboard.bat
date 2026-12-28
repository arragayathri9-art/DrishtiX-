@echo off
title DRISHTIX — Visual Assistance AI Dashboard
cd /d "%~dp0"

if exist ".venv\Scripts\streamlit.exe" (
    echo Starting DRISHTIX using .venv (CUDA PyTorch + Torchvision)...
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    echo .venv does not have streamlit installed yet.
    echo To enable GPU PyTorch + Torchvision + Streamlit together, run:
    echo   .venv\Scripts\python.exe -m pip install streamlit pandas altair pyttsx3 pywin32
    echo.
    where streamlit >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        echo Starting UI inspection mode using system streamlit...
        streamlit run app.py
    ) else (
        pause
    )
)
