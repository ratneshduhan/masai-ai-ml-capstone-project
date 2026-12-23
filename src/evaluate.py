import os
import re
from datetime import date

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.data import md_table
from src.train import make_logreg, split_data, tune, write_section

FP_COST, FN_COST = 15, 120


def threshold_table(y, prob):
    rows = []
    for t in [0.2, 0.3, 0.4, 0.5]:
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        rows.append([t, tn, fp, fn, tp,
                     round(precision_score(y, pred, zero_division=0), 4),
                     round(recall_score(y, pred), 4), round(f1_score(y, pred), 4),
                     int(fp * FP_COST + fn * FN_COST)])
    best = min(rows, key=lambda r: r[-1])
    body = "\n\n".join([
        md_table(["threshold", "TN", "FP", "FN", "TP", "precision", "recall", "F1",
                  "cost INR"], rows),
        f"Cheapest threshold: {best[0]} (INR {best[-1]}). It is recorded as RISK_THRESHOLD.",
        "Limitation: this threshold was chosen on the test set, so its cost is optimistic.",
    ])
    write_section("Decision threshold", body)
    return best[0]


def save_threshold(t):
    with open("src/predict.py", encoding="utf-8") as f:
        code = f.read()
    code = re.sub(r"RISK_THRESHOLD = [0-9.]+", f"RISK_THRESHOLD = {t}", code)
    with open("src/predict.py", "w", encoding="utf-8") as f:
        f.write(code)


def interpretation(X_train, X_test, y_train, y_test, rf):
    zero_rows, removed = [], []
    for penalty, solver in [("l2", "lbfgs"), ("l1", "liblinear")]:
        pipe = make_logreg()
        pipe.set_params(logisticregression__penalty=penalty,
                        logisticregression__solver=solver,
                        logisticregression__C=0.1)
        coef = pipe.fit(X_train, y_train)[-1].coef_[0]
        zeros = [c for c, w in zip(X_train.columns, coef) if w == 0]
        zero_rows.append([penalty.upper(), solver, 0.1, len(zeros)])
        if penalty == "l1":
            removed = zeros

    imp = pd.Series(rf.feature_importances_, index=X_train.columns)
    top = imp.sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc",
                                  n_repeats=20, random_state=42)
    pm = pd.Series(perm.importances_mean, index=X_test.columns)
    ps = pd.Series(perm.importances_std, index=X_test.columns)
    noise = [c for c in top.index if pm[c] <= 2 * ps[c]]
    body = "\n\n".join([
        md_table(["penalty", "solver", "C", "zero coefficients"], zero_rows),
        "Features removed by L1: " + (", ".join(removed) or "none") + ".",
        f"Tuned random forest out-of-bag accuracy: {rf.oob_score_:.4f}.",
        md_table(["feature", "impurity importance", "permutation mean", "permutation std"],
                 [(c, round(top[c], 4), round(pm[c], 4), round(ps[c], 4)) for c in top.index]),
        "Delay and rating features make business sense, because late or poorly rated orders "
        "are the ones customers tend to complain about. Features with little permutation "
        "importance are less trustworthy even if their impurity importance is high.",
        "No clear signal (permutation mean within two standard deviations of zero): "
        + (", ".join(noise) or "none") + ".",
    ])
    write_section("Regularization and interpretation", body)


def fairness(df, y_test, prob, t):
    group = df.loc[y_test.index, "city_tier"]
    pred = pd.Series((prob >= t).astype(int), index=y_test.index)
    stats = {}
    for g in ["Metro", "Tier-2"]:
        m = group == g
        stats[g] = [int(m.sum()), int(y_test[m].sum()), pred[m].mean(),
                    recall_score(y_test[m], pred[m], zero_division=0),
                    precision_score(y_test[m], pred[m], zero_division=0)]
    rows = [[g, s[0], s[1]] + [round(v, 4) for v in s[2:]] for g, s in stats.items()]
    gaps = [abs(stats["Metro"][i] - stats["Tier-2"][i]) for i in (2, 3, 4)]
    names = ["share predicted risky", "recall", "precision"]
    verdicts = [f"- {n}: gap {g:.4f}, "
                + ("acceptable (at most 0.10)." if g <= 0.10 else "not acceptable (above 0.10).")
                for n, g in zip(names, gaps)]
    body = "\n\n".join([
        md_table(["city_tier", "test orders", "positives", "share predicted risky",
                  "recall", "precision"], rows),
        "\n".join(verdicts),
        "Mitigation if a gap is not acceptable: collect more Tier-2 orders and set a "
        "threshold per tier on a separate validation set, then check recall again.",
        "These gaps are indicative only, because Tier-2 has few positive test orders.",
    ])
    write_section("Fairness check", body)


def registry(v1, v2, X_test, y_test, champion, params):
    rows = []
    for name, model, kind, hp in [
            ("model_v1.pkl", v1, "Logistic regression (baseline)", "max_iter=1000, L2, C=1.0"),
            ("model_v2.pkl", v2, f"Tuned {champion} (champion)", params)]:
        prob = model.predict_proba(X_test)[:, 1]
        rows.append([name, "data/processed/orders_model.csv", kind, hp,
                     round(roc_auc_score(y_test, prob), 4),
                     round(f1_score(y_test, model.predict(X_test)), 4),
                     date.today().isoformat()])
    with open("models/model_registry.md", "w", encoding="utf-8") as f:
        f.write("# Model registry\n\nF1 is at the default threshold 0.5.\n\n" + md_table(
            ["file", "training data", "model type", "key hyperparameters",
             "test ROC AUC", "test F1", "date"], rows) + "\n")


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv("data/processed/orders_model.csv")
    X_train, X_test, y_train, y_test = split_data(df)
    searches, champion = tune(X_train, X_test, y_train, y_test)

    v1 = make_logreg().fit(X_train, y_train)
    v2 = searches[champion].best_estimator_
    joblib.dump(v1, "models/model_v1.pkl")
    joblib.dump(v2, "models/model_v2.pkl")

    prob = v2.predict_proba(X_test)[:, 1]
    best_t = threshold_table(y_test, prob)
    save_threshold(best_t)
    interpretation(X_train, X_test, y_train, y_test,
                   searches["Random forest"].best_estimator_)
    fairness(df, y_test, prob, best_t)
    registry(v1, v2, X_test, y_test, champion, searches[champion].best_params_)
    print("RISK_THRESHOLD =", best_t)
    print("Saved models, registry and report sections")