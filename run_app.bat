@echo off
cd /d "%~dp0"
if not exist models\detector.joblib python train_model.py
python -m streamlit run app.py
