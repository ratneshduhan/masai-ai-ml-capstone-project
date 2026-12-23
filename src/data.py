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


if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    with open("docs/data_audit.md", "w", encoding="utf-8") as f:
        f.write(audit_report(read_orders()))
    print("Saved docs/data_audit.md")
    
    