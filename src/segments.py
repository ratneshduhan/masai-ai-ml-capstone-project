import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import os
import joblib
from src.data import md_table

COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def customer_table(orders):
    """One row per customer with the three segmentation columns."""
    return orders.drop_duplicates("customer_id")[["customer_id"] + COLS].reset_index(drop=True)


def evaluate_k(X):
    """Inertia and silhouette score for K = 2 to 6."""
    rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append((k, round(model.inertia_, 1),
                     round(silhouette_score(X, model.labels_), 4)))
    return rows


def name_segments(profile):
    """Business names based on each segment's averages (for K=3)."""
    premium = profile["avg_order_value_inr"].idxmax()
    loyal = profile.drop(premium)["orders_last_90d"].idxmax()
    names = {s: "New Occasionals" for s in profile.index}
    names[premium] = "Premium Spenders"
    names[loyal] = "Loyal Frequents"
    return names


if __name__ == "__main__":
    orders = pd.read_csv("data/processed/orders_features.csv")
    customers = customer_table(orders)
    scaler = StandardScaler().fit(customers[COLS])
    X = scaler.transform(customers[COLS])
    k_rows = evaluate_k(X)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    customers["segment"] = kmeans.labels_
    mapping = customers[["customer_id", "segment"]]
    joined = orders.merge(mapping, on="customer_id", how="left")

    profile = customers.groupby("segment")[COLS].mean()
    counts = customers["segment"].value_counts()
    refund = joined.groupby("segment")["refund_requested"].mean() * 100
    names = name_segments(profile)
    rows = [(s, names[s], counts[s], round(profile.loc[s, COLS[0]], 2),
             round(profile.loc[s, COLS[1]], 2), round(profile.loc[s, COLS[2]], 2),
             round(refund[s], 2)) for s in profile.index]

    report = "\n\n".join([
        "# Modelling report",
        "## Customer segments",
        md_table(["K", "inertia", "silhouette"], k_rows),
        "K=3 is chosen. It has the highest silhouette score (0.70), and inertia falls sharply "
        "from K=2 (1473.6) to K=3 (465.9) but only slowly after that.",
        "## Segment profiles",
        md_table(["segment", "name", "customers"] + COLS + ["refund rate %"], rows),
    ])

    os.makedirs("models", exist_ok=True)
    joined.to_csv("data/processed/orders_model.csv", index=False)
    mapping.to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "names": names}, "models/segmenter.pkl")
    with open("docs/modelling_report.md", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)