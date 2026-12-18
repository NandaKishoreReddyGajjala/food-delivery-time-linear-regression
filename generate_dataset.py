"""
generate_dataset.py
-------------------
Creates a synthetic "Food Delivery Time" dataset for a SIMPLE linear regression
project (one feature -> one target).

The story
  A food-delivery app records how far each order travelled (km) and how long it
  took to arrive (minutes). Every delivery has a fixed overhead (restaurant prep,
  rider pickup) plus a per-km travel time, plus random noise (traffic, lifts,
  waiting at the door).

The data is built from a KNOWN straight line:

    delivery_time_min = 12.0 + 3.5 * distance_km + noise(sd = 4 min)

so linear regression should recover an intercept close to 12 and a slope close
to 3.5. That makes it a clean sandbox for learning what the two numbers mean.

Run:  python generate_dataset.py   ->  writes data/delivery_times.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = 500

TRUE_INTERCEPT = 12.0   # minutes of fixed overhead (prep + pickup)
TRUE_SLOPE = 3.5        # extra minutes per km travelled
NOISE_SD = 4.0          # minutes of random variation

OUT_PATH = Path(__file__).parent / "data" / "delivery_times.csv"


def make_dataset(n=N, seed=SEED):
    rng = np.random.default_rng(seed)

    # Most orders are short hops; a few go across town (right-skewed, 0.5-15 km).
    distance_km = rng.gamma(shape=2.5, scale=2.0, size=n).clip(0.5, 15.0)

    noise = rng.normal(0, NOISE_SD, size=n)
    delivery_time = TRUE_INTERCEPT + TRUE_SLOPE * distance_km + noise
    delivery_time = delivery_time.clip(8, None)  # nothing arrives in < 8 min

    return pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "distance_km": distance_km.round(2),
        "delivery_time_min": delivery_time.round(1),
    })


if __name__ == "__main__":
    df = make_dataset()
    OUT_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH.name}  ({len(df)} rows, {df.shape[1]} cols)")
    print(df.describe().round(2))
    print(f"\nTrue line: delivery_time_min = {TRUE_INTERCEPT} + {TRUE_SLOPE} * distance_km"
          f"  (+ noise sd={NOISE_SD})")
