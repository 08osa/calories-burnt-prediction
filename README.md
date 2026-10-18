# Calories Burnt Prediction (ML + Streamlit)

> AI course project · Python · scikit-learn · XGBoost · TensorFlow/Keras · Streamlit

This project predicts **how many calories a workout burns** from simple body and exercise measurements. Six regression models are compared, and the best ones are served in an interactive **Streamlit web app**.

## Results

<p align="center"><img src="figure6_model_comparison_mae.png" width="80%" alt="Model comparison - test MAE"></p>

| Model | Test MAE (kcal) |
|---|---|
| **Neural network** (Dense 64 → 32 → 1) | **0.37** |
| XGBoost regressor | 1.50 |
| Random forest | 1.71 |
| Ridge | 8.44 |
| Linear regression | 8.44 |
| Lasso | 9.14 |

The non-linear models are about **5-25× more accurate** than the linear baselines. The app uses **XGBoost** (`app.py`) or the **neural network** (`app_nn.py`).

## Data
15,000 workout sessions from two CSVs joined on `User_ID`:

- `exercise.csv`: `Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp`
- `calories.csv`: target `Calories`

| Calories vs. features | Feature distributions |
|---|---|
| <img src="docs/feature_scatter.png" width="400"> | <img src="docs/distributions.png" width="400"> |

`Duration` and `Body_Temp` correlate most strongly with calories burnt (correlation > 0.9).

## Pipeline
1. Merge the CSVs, encode gender (male = 0, female = 1) and check for missing values.
2. Explore the data: distributions, scatter plots and a correlation heat-map.
3. Split 80/20 and standardise the features with `StandardScaler`.
4. Train Linear, Lasso, Ridge, Random Forest, XGBoost and a Keras MLP, then compare test MAE.
5. Save the best model and scaler (`.xgb`, `.keras`, `.joblib`) for the web app.

## Run the web app
```bash
pip install -r requirements.txt
streamlit run app.py        # XGBoost version
streamlit run app_nn.py     # neural-network version
```
Run the command from the repository root, then open http://localhost:8501. Enter gender, age, height, weight, duration, heart rate and body temperature to get the predicted calories.

> **Free hosting:** the app can be deployed on [Streamlit Community Cloud](https://streamlit.io/cloud). Sign in with GitHub, choose this repository and set `app.py` as the entry point.

## Repository contents
| Path | |
|---|---|
| `app.py`, `app_nn.py` | Streamlit apps |
| `notebooks/` | EDA, training and model comparison |
| `calories.csv`, `exercise.csv` | Dataset |
| `*.xgb`, `*.keras`, `scaler_*.joblib` | Trained models and scalers |

> `.joblib` files are Python pickles. Only load them from sources you trust.
