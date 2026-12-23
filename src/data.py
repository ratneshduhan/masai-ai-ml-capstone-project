import os

import numpy as np
import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    """Return the orders file as a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    """Return the tickets file as a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return basic data-quality facts about an orders DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(include=[np.number]),
    }


def md_table(header, rows):
    """Format a header and rows as a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def audit_report(raw):
    """Build the text of the raw-data audit."""
    a = audit_orders(raw)
    desc = a["describe"].round(2)
    parts = [
        "# Data audit",
        f"Raw shape: {a['shape'][0]} rows, {a['shape'][1]} columns. "
        f"Fully duplicated rows: {a['duplicate_rows']}.",
        "## Columns",
        md_table(["column", "dtype", "missing"],
                 [(c, a["dtypes"][c], a["missing"][c]) for c in raw.columns]),
        "## Numeric summary",
        md_table(["statistic"] + list(desc.columns),
                 [[i] + list(desc.loc[i]) for i in desc.index]),
    ]
    return "\n\n".join(parts) + "\n"

def clean_orders(df):
    """Deduplicate, parse dates, impute, and flag high-value outliers."""
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    q1, q3 = out["order_value_inr"].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    out["is_high_value_order"] = ~out["order_value_inr"].between(low, high)
    return out


def cleaning_notes(raw, clean):
    """Explain each cleaning choice for the audit."""
    unique = raw.drop_duplicates()
    lines = [
        "## Cleaning choices",
        "- Exact duplicate rows are removed, keeping the first, so no order is counted twice.",
        "- order_date is parsed with the explicit format %d-%m-%Y so day and month are not swapped.",
        f"- restaurant_rating is filled with the median ({unique['restaurant_rating'].median()}). "
        "Ratings are bounded, and the median is not pulled by extreme values.",
        f"- customer_age is filled with the median ({unique['customer_age'].median()}), "
        "a typical age that is robust to skew.",
        f"- {int(clean['is_high_value_order'].sum())} orders are flagged is_high_value_order by the "
        "IQR rule. Deleting them would be wrong: most are plausible large orders, and removing "
        "them would bias the data against customers who place big orders.",
        f"- Cleaned shape: {clean.shape[0]} rows, {clean.shape[1]} columns.",
        "\n## Feature choices",
        "- distance_band edges (km): 0, 2, 4, 7, 10, infinity (very_short, short, medium, "
        "long, very_long). Each band includes its upper edge.",
        "- membership_level_code maps Basic=0, Silver=1, Gold=2. An alphabetical encoding would "
        "give Basic=0, Gold=1, Silver=2. That puts Gold below Silver and breaks the real order.",
        "- Features are not scaled here. The scaler is fitted later on the training part only, "
        "so test-set statistics do not leak into the model. Cleaning and segmentation statistics "
        "are computed on all rows by design, which is a known simplification.",
    ]
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    raw = read_orders()
    clean = clean_orders(raw)
    assert len(clean) == 4000
    assert clean.isna().sum().sum() == 0
    assert clean["order_id"].is_unique
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    with open("docs/data_audit.md", "w", encoding="utf-8") as f:
        f.write(audit_report(raw) + "\n" + cleaning_notes(raw, clean))
    print("Saved orders_clean.csv and data_audit.md", clean.shape)
    
    