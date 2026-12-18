"""
train.py
--------
Simple linear regression: predict delivery time (minutes) from distance (km).

Run:  python train.py

  1. Loads data/delivery_times.csv
  2. 80/20 train/test split, fits LinearRegression
  3. Prints the fitted line, R^2, MAE, RMSE
  4. Saves model.joblib (refit on all rows) for the Streamlit app
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "delivery_times.csv"
MODEL_PATH = HERE / "model.joblib"
FEATURE, TARGET = "distance_km", "delivery_time_min"


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[[FEATURE]], df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    print(f"Fitted line: delivery_time = {model.intercept_:.2f} + {model.coef_[0]:.2f} * distance_km")
    print(f"  Intercept: {model.intercept_:.2f} min of fixed overhead (prep + pickup)")
    print(f"  Slope    : {model.coef_[0]:.2f} extra minutes per km")
    print(f"Test R^2 : {r2:.4f}")
    print(f"Test MAE : {mae:.2f} min")
    print(f"Test RMSE: {rmse:.2f} min")

    final = LinearRegression().fit(X, y)  # refit on all rows for deployment
    joblib.dump(
        {"model": final, "feature": FEATURE, "target": TARGET,
         "metrics": {"r2": r2, "mae": mae, "rmse": rmse}},
        MODEL_PATH,
    )
    print(f"Saved -> {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
