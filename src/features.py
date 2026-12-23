import numpy as np
import pandas as pd

from src.data import clean_orders, read_orders

DISTANCE_EDGES = [0, 2, 4, 7, 10, np.inf]
DISTANCE_LABELS = ["very_short", "short", "medium", "long", "very_long"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
# Fixed category lists, so a single order gets the same columns as the full table.
NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani",
                         "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Return a new DataFrame with the engineered features added (no scaling)."""
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])
    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)

    for col, categories in NOMINAL.items():
        for category in categories:
            out[f"{col}_{category}"] = (out[col] == category).astype(int)
    return out


if __name__ == "__main__":
    features = build_features(clean_orders(read_orders()))
    assert features["distance_band"].notna().all()
    assert features["membership_level_code"].notna().all()
    features.to_csv("data/processed/orders_features.csv", index=False)
    print("Saved orders_features.csv", features.shape)