@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  echo [0] Creating the virtual environment...
  python -m venv .venv
)
echo [1/4] Installing the dependencies...
.venv\Scripts\python.exe -m pip install -q -r requirements.txt
echo [2/4] Downloading the data...
.venv\Scripts\python.exe src\fetch_real_data.py
echo [3/4] Training XGBoost with MLflow...
.venv\Scripts\python.exe src\train.py
echo [4/4] Evaluation: full URL and host name only...
.venv\Scripts\python.exe src\eval_honest.py
echo Done. Results in results_honest.md
pause