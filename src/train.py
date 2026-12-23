from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import md_table

TARGET = "refund_requested"
REPORT = "docs/modelling_report.md"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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


def make_logreg():
    """Scaler and model together, so the scaler only ever sees training data."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def test_metrics(model, X_test, y_test):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return [round(precision_score(y_test, pred, zero_division=0), 4),
            round(recall_score(y_test, pred), 4),
            round(f1_score(y_test, pred), 4),
            round(roc_auc_score(y_test, prob), 4)]


def baselines(X_train, X_test, y_train, y_test):
    dummy = accuracy_score(y_test, [0] * len(y_test))
    model = make_logreg().fit(X_train, y_train)
    tn, fp, fn, tp = confusion_matrix(y_test, model.predict(X_test)).ravel()
    body = "\n\n".join([
        f"Always predicting 'no refund' gives test accuracy {dummy:.4f}.",
        "Accuracy is a poor measure here because a model that never finds a single refund "
        "still scores highly on this imbalanced target. Precision, recall, F1 and ROC AUC "
        "show how well the refund orders themselves are identified.",
        "Logistic regression confusion matrix (test set):",
        md_table(["", "predicted no refund", "predicted refund"],
                 [("actual no refund", tn, fp), ("actual refund", fn, tp)]),
        md_table(["precision", "recall", "F1", "ROC AUC"],
                 [test_metrics(model, X_test, y_test)]),
    ])
    write_section("Baselines", body)
    print(body)
    
    CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_models():
    return {
        "Logistic regression": make_logreg(),
        "Random forest": RandomForestClassifier(n_estimators=300, oob_score=True,
                                                random_state=42),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                 eval_metric="logloss", random_state=42),
    }


def compare_models(X_train, X_test, y_train, y_test):
    rows, notes = [], []
    for name, model in make_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=CV, scoring="roc_auc")
        model.fit(X_train, y_train)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        gap = train_auc - scores.mean()
        rows.append([name] + test_metrics(model, X_test, y_test)
                    + [round(scores.mean(), 4), round(scores.std(), 4)])
        verdict = "suggests overfitting" if gap > 0.05 else "does not suggest serious overfitting"
        notes.append(f"- {name}: training ROC AUC {train_auc:.4f}, cross-validated "
                     f"{scores.mean():.4f}, gap {gap:.4f}. This {verdict}.")
    body = "\n\n".join([
        md_table(["model", "precision", "recall", "F1", "test ROC AUC",
                  "CV AUC mean", "CV AUC std"], rows),
        "\n".join(notes),
        "A gap above 0.05 is treated as a sign of overfitting.",
    ])
    write_section("Model comparison", body)
    print(body)

if __name__ == "__main__":
    df = pd.read_csv("data/processed/orders_model.csv")
    X_train, X_test, y_train, y_test = split_data(df)

    rows = [(name, len(y), int((y == 0).sum()), int((y == 1).sum()), round(100 * y.mean(), 2))
            for name, y in [("train", y_train), ("test", y_test)]]
    body = md_table(["part", "orders", "no refund", "refund", "refund rate %"], rows)
    write_section("Train/test split", body)
    print(body)
    print("Model inputs:", list(X_train.columns))
    baselines(X_train, X_test, y_train, y_test)
    compare_models(X_train, X_test, y_train, y_test)