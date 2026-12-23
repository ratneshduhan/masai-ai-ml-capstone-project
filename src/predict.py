from functools import lru_cache

import joblib
import pandas as pd

from src.features import build_features
from src.train import make_X

RISK_THRESHOLD = 0.2  # set by src/evaluate.py from the cost table


@lru_cache(maxsize=None)
def load_model(version="v2"):
    """Load models/model_v1.pkl or models/model_v2.pkl."""
    return joblib.load(f"models/model_{version}.pkl")


@lru_cache(maxsize=None)
def segment_map():
    table = pd.read_csv("data/processed/customer_segments.csv")
    return dict(zip(table["customer_id"], table["segment"]))


def _probabilities(orders, version="v2"):
    df = build_features(orders)
    df["segment"] = df["customer_id"].map(segment_map())
    model = load_model(version)
    X = make_X(df)[list(model.feature_names_in_)]
    return model.predict_proba(X)[:, 1]


def predict_one(order_dict):
    """Risk probability for one cleaned order."""
    return float(_probabilities(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv):
    """Score a whole file, write probabilities and flags, and return them."""
    orders = pd.read_csv(input_csv)
    prob = _probabilities(orders).astype(float)
    result = pd.DataFrame({"order_id": orders["order_id"], "probability": prob,
                           "flag": prob >= RISK_THRESHOLD})
    result.to_csv(output_csv, index=False)
    return result