@echo off
setlocal

echo ===============================================
echo Customer Segmentation - Quick Launcher
echo ===============================================

if not exist ".venv" (
    echo [1/4] Creating virtual environment...
    python -m venv .venv
)

echo [2/4] Activating virtual environment...
call ".venv\Scripts\activate.bat"

echo [3/4] Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

if not exist "sample_customers.csv" (
    echo [4/4] Generating sample dataset...
    python -c "from src.data_utils import create_sample_dataset; create_sample_dataset(300).to_csv('sample_customers.csv', index=False)"
)

echo Launching Streamlit app...
streamlit run app.py

endlocal
