# Food Delivery Time Prediction — Simple Linear Regression

The most basic regression project: predict **how long a food delivery takes (minutes)**
from **how far it travels (km)** with a one-feature `LinearRegression`, plus a
Streamlit app for interactive predictions.

**Live app:** https://food-delivery-time-linear-regression.streamlit.app ·
**Kaggle notebook:** https://www.kaggle.com/code/nandakishorereddy1/food-delivery-time-simple-linear-regression ·
**Kaggle dataset:** https://www.kaggle.com/datasets/nandakishorereddy1/food-delivery-time-vs-distance

The dataset is **synthetic** — I generated it myself from a known line so the model's
output can be checked against the truth:

```
delivery_time_min = 12.0 + 3.5 × distance_km + noise (sd = 4 min)
```

## Results

| | Value |
|---|---|
| Fitted line (train split) | 11.59 + 3.60 × distance_km |
| Test R² | 0.861 |
| Test MAE | 3.24 min |
| Test RMSE | 4.02 min (≈ the 4-min noise floor) |

**Reading the line:** the intercept (~12 min) is fixed overhead — restaurant prep and
rider pickup; the slope (~3.5 min/km) is the extra time for each kilometre travelled.

## Dataset — `data/delivery_times.csv` (500 rows)

| Column | Description |
|---|---|
| `order_id` | Row id, 1–500 |
| `distance_km` | Restaurant → customer distance, 0.5–15 km (right-skewed) |
| `delivery_time_min` | Minutes from order to doorstep (target) |

## Project structure

```
delivery_time_prediction/
├── data/delivery_times.csv               # generated dataset
├── generate_dataset.py                   # creates the dataset (seed 42)
├── delivery_time_linear_regression.ipynb # EDA → fit → evaluate → residuals → save
├── train.py                              # script version of the notebook
├── model.joblib                          # saved model + test metrics
├── streamlit_app.py                      # Streamlit app
└── requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
python generate_dataset.py      # optional: dataset is already included
python train.py                 # optional: model is already included
streamlit run streamlit_app.py
```
