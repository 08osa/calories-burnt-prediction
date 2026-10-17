# Calories Burnt Prediction

Machine-learning project (AI course) that predicts the calories burnt during a workout from personal and exercise metrics, with a Streamlit web app on top.

## Features
Inputs used by the models: `Gender`, `Age`, `Height`, `Weight`, `Duration`, `Heart_Rate`, `Body_Temp`.

## Contents
| File | Purpose |
|---|---|
| `app.py` | Streamlit app using the XGBoost regressor |
| `app_nn.py` | Streamlit app variant using the Keras neural network |
| `notebooks/` | Data exploration, training and model comparison |
| `calories.csv`, `exercise.csv` | Datasets used for training |
| `calories_xgboost_full_features.xgb`, `calories_nn_model_final.keras` | Trained models |
| `scaler_*.joblib` | Fitted feature scalers |
| `figure6_model_comparison_mae.png` | MAE comparison of the models |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run the command from the repository root: the app loads the model and scaler files from the working directory.

> Note: `.joblib` files are Python pickles - only load them from sources you trust.
