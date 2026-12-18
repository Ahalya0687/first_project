# Airline Passenger Satisfaction — End-to-End ML & React Web App

An end-to-end machine learning project trained on the Kaggle Airline Passenger Satisfaction dataset (`129,880` rows, `24` columns), served via a local **FastAPI** backend and an interactive **React (Vite)** frontend.

## Project Structure

```text
airline-satisfaction-project/
├── data/                  # Raw CSV dataset (airline_passenger_satisfaction.csv)
├── notebooks/             # ml_pipeline.py — complete 11-step ML pipeline
├── eda_charts/            # Saved EDA, model comparison, ROC, and feature importance PNGs
├── models/                # Persisted best model, scaler, encoders, feature list, metadata
├── backend/               # FastAPI server (main.py) + backend requirements.txt
├── frontend/              # Vite + ReactJS interactive prediction app
├── requirements.txt       # Full Python dependencies with pinned versions
└── README.md
```

## Installation

### 1. Python Environment (ML Pipeline & FastAPI Backend)

```powershell
cd airline-satisfaction-project
python -m pip install -r requirements.txt
```

*(If `python` is not on your default PATH on Windows, use your Anaconda/Python executable directly, e.g. `C:\ProgramData\anaconda3\python.exe`.)*

### 2. Node.js Dependencies (React Frontend)

Node.js (`v26.15.0`) was placed in `%LOCALAPPDATA%\Programs\nodejs\node-v26.15.0-win-x64`. If `node` / `npm` is not yet on your terminal `PATH`, prepend it for your session (and use `npm.cmd` in PowerShell if script execution policy blocks `npm.ps1`):

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\nodejs\node-v26.15.0-win-x64;" + $env:PATH
cd airline-satisfaction-project\frontend
npm.cmd install
```

## Running the Project

### 1. Run the ML Pipeline (Optional — artifacts are already saved in `models/`)

```powershell
cd airline-satisfaction-project
python notebooks/ml_pipeline.py
```

### 2. Start the FastAPI Backend (`http://localhost:8000`)

```powershell
cd airline-satisfaction-project\backend
python -m uvicorn main:app --reload --port 8000
```

Endpoints:
- `GET http://localhost:8000/health` — returns `{"status": "ok", "model": "XGBoost"}`
- `POST http://localhost:8000/predict` — accepts the 22 passenger/flight/service features and returns `{"prediction": "...", "probability_satisfied": ...}`

### 3. Start the React Frontend (`http://localhost:5173`)

In a second terminal:

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\nodejs\node-v26.15.0-win-x64;" + $env:PATH
cd airline-satisfaction-project\frontend
npm.cmd install && npm.cmd run dev
```

*(If Node.js is already on your global `PATH` and PowerShell scripts are allowed, `npm install && npm run dev` works directly.)*

Open `http://localhost:5173` in your browser, adjust the sliders and dropdowns, and click **Predict Satisfaction**.

## Model Comparison Results (80/20 Stratified Split, `RANDOM_STATE = 42`)

| Model | Train Accuracy | Test Accuracy | Train-Test Gap | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Winner)** | **0.9758** | **0.9659** | **+0.0099** | **0.9746** | **0.9462** | **0.9602** | **0.9955** |
| Random Forest | 0.9728 | 0.9593 | +0.0135 | 0.9652 | 0.9404 | 0.9526 | 0.9934 |
| Decision Tree | 0.9549 | 0.9515 | +0.0035 | 0.9620 | 0.9249 | 0.9431 | 0.9890 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

All four models show minimal train-test gaps (< 1.4%), confirming strong generalization without overfitting or underfitting. **XGBoost** achieved the highest test accuracy (`96.59%`), F1-score (`0.9602`), and ROC-AUC (`0.9955`), and is deployed in the FastAPI backend.

## Top Satisfaction Drivers (Step 11)

Both XGBoost (winning model) and Random Forest agree closely on the primary factors driving passenger satisfaction:

1. **Online Boarding** (`0.2744` XGBoost / `0.1818` Random Forest)
2. **Class — Business** (`0.1656` XGBoost / `0.0918` Random Forest)
3. **In-flight Wifi Service** (`0.1278` XGBoost / `0.1568` Random Forest)
4. **Type of Travel** (`0.1079` XGBoost / `0.0961` Random Forest)
5. **Customer Type** (`0.0592` XGBoost / `0.0367` Random Forest)
6. **In-flight Entertainment** (`0.0521` XGBoost / `0.0580` Random Forest)

**Summary:** Digital convenience and cabin experience dominate passenger satisfaction far more than minor flight delays or demographic factors. **Online Boarding** is the single strongest predictor across both XGBoost and Random Forest, followed closely by **In-flight Wifi Service**, indicating that seamless pre-flight digital check-in and reliable onboard connectivity strongly separate satisfied passengers from dissatisfied ones. Cabin class (**Business** vs **Economy**) and **Type of Travel** (**Business** vs **Personal**) also exert major influence, as business-class and business travelers exhibit markedly higher satisfaction baselines. Returning passengers (**Customer Type**) and core onboard comfort features—specifically **In-flight Entertainment**, **Seat Comfort**, **Leg Room Service**, and **Cleanliness**—reinforce positive experiences once airborne. Together, these findings suggest airlines gain the highest satisfaction return by investing in online boarding UX, fast onboard Wi-Fi, and cabin comfort upgrades rather than focusing solely on schedule tweaks.
