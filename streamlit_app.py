"""
streamlit_app.py
----------------
Food delivery time predictor — simple linear regression.

Run:  streamlit run streamlit_app.py
(model.joblib is included; regenerate it with `python train.py`.)
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent

st.set_page_config(page_title="Delivery Time — Linear Regression", page_icon="🛵", layout="wide")


@st.cache_resource
def load_bundle():
    try:
        return joblib.load(HERE / "model.joblib")
    except Exception:
        # e.g. scikit-learn version mismatch on the host: retrain (takes milliseconds)
        import train
        train.main()
        return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "delivery_times.csv")


bundle = load_bundle()
model, metrics = bundle["model"], bundle["metrics"]
df = load_data()
b0, b1 = float(model.intercept_), float(model.coef_[0])

st.title("🛵 Food Delivery Time Predictor")
st.caption("Simple linear regression: one feature (distance) → one target (minutes).")

st.sidebar.header("Order")
distance = st.sidebar.slider("Distance to customer (km)", 0.5, 15.0, 5.0, 0.1)
pred = float(model.predict(pd.DataFrame({"distance_km": [distance]}))[0])

c1, c2, c3 = st.columns(3)
c1.metric("Predicted delivery time", f"{pred:.1f} min")
c2.metric("Typical error (MAE)", f"± {metrics['mae']:.1f} min")
c3.metric("Test R²", f"{metrics['r2']:.3f}")

left, right = st.columns([1.4, 1])

with left:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["distance_km"], df["delivery_time_min"], alpha=0.3, s=12, label="past orders")
    xs = np.linspace(0, 15, 100)
    ax.plot(xs, b0 + b1 * xs, "r-", lw=2, label="fitted line")
    ax.scatter([distance], [pred], s=150, c="gold", edgecolors="black", zorder=5, label="your order")
    ax.set_xlabel("distance_km")
    ax.set_ylabel("delivery_time_min")
    ax.legend()
    st.pyplot(fig)

with right:
    st.subheader("How the prediction is built")
    st.latex(rf"\text{{time}} = {b0:.2f} + {b1:.2f} \times \text{{distance}}")
    st.markdown(
        f"- **Intercept {b0:.1f} min** — fixed overhead (prep + pickup).\n"
        f"- **Slope {b1:.2f} min/km** — extra time for each km.\n\n"
        f"For **{distance:.1f} km**: {b0:.1f} + {b1:.2f} × {distance:.1f} = **{pred:.1f} min**"
    )
    st.info("The data is synthetic, generated from 12 + 3.5 × distance + noise (sd 4 min).")

with st.expander("Dataset preview"):
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)
