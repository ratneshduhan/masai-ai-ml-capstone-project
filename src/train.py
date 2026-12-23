import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import md_table

TARGET = "refund_requested"
REPORT = "docs/modelling_report.md"
# IDs, text columns (already encoded) and the target are not model inputs.
DROP = ["order_id", "customer_id", "order_date", "city", "city_tier", "cuisine_category",
        "membership_level", "payment_mode", "weather", "distance_band", "segment", TARGET]


def make_X(df):
    """Numeric model inputs, with segment one-hot encoded."""
    X = df.drop(columns=DROP, errors="ignore").copy()
    for s in [0, 1, 2]:
        X[f"segment_{s}"] = (df["segment"] == s).astype(int)
    return X.astype(float)


def split_data(df):
    """Stratified 80/20 split."""
    return train_test_split(make_X(df), df[TARGET], test_size=0.2,
                            stratify=df[TARGET], random_state=42)


def write_section(title, body):
    """Add a section to the report, replacing it and anything after it on a rerun."""
    with open(REPORT, encoding="utf-8") as f:
        text = f.read().split(f"## {title}")[0].rstrip()
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(f"{text}\n\n## {title}\n\n{body}\n")


if __name__ == "__main__":
    df = pd.read_csv("data/processed/orders_model.csv")
    X_train, X_test, y_train, y_test = split_data(df)

    rows = [(name, len(y), int((y == 0).sum()), int((y == 1).sum()), round(100 * y.mean(), 2))
            for name, y in [("train", y_train), ("test", y_test)]]
    body = md_table(["part", "orders", "no refund", "refund", "refund rate %"], rows)
    write_section("Train/test split", body)
    print(body)
    print("Model inputs:", list(X_train.columns))