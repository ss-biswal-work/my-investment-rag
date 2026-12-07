@echo off
echo Setting up Python environment on this PC...
rmdir /s /q .venv 2>nul
python -m venv .venv
call .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
echo.
echo Done! Open cmd in this folder, run ".venv\Scripts\activate", then run your scripts.
pause