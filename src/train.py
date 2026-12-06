"""Train and evaluate the fraud model.   Run:  python src/train.py

Evaluation design (explained in README):
  * Time-based hold-out: train on the oldest 80% of payments, test on the newest 20%.
    This mimics real use (the model predicts FUTURE payments).
  * Metrics suited to rare fraud (~1.2%): PR-AUC and precision@k, not accuracy.
  * Several comparison models so we can see if ML is really needed.
  * 5-fold stratified cross-validation as a stability check.
"""
import json
import logging

import joblib
import matplotlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, METRICS_PATH, MODEL_PATH, ROOT
from features import FEATURE_COLUMNS, QUOTE_FEATURES, load_training_frame, make_features
from log_setup import get_logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = get_logger("train")
SEED = 42


def precision_at_k(y_true, scores, k):
    """Of the k payments the model finds MOST suspicious, how many are really fraud?"""
    top = np.argsort(scores)[::-1][:k]
    return float(np.asarray(y_true)[top].mean())


def evaluate(name, y_true, scores, threshold=0.5):
    k = int(y_true.sum())
    pred = (scores >= threshold).astype(int)
    out = {
        "model": name,
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        f"precision_at_{k}": round(precision_at_k(y_true, scores, k), 4),
        "precision_at_10": round(precision_at_k(y_true, scores, 10), 4),
        "precision@0.5": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall@0.5": round(float(recall_score(y_true, pred, zero_division=0)), 4),
    }
    log.info("eval %s", out)
    return out


def new_gbm():
    # class_weight='balanced' gives the rare fraud class more weight while learning.
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.1, max_iter=150,
                                          class_weight="balanced", random_state=SEED)


def main():
    df = load_training_frame(DATA_DIR)
    y = df["is_flagged_fraud"].values
    X = make_features(df)
    log.info("loaded %d payments, %d fraud (%.2f%%)", len(df), y.sum(), 100 * y.mean())

    cut = int(len(df) * 0.8)                     # time-based split (df sorted by paid_at)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y[:cut], y[cut:]
    log.info("train=%d (fraud %d) | test=%d (fraud %d) | test starts %s",
             len(Xtr), ytr.sum(), len(Xte), yte.sum(), df["paid_at"].iloc[cut])

    results = []

    # 1) Simple rule: "charged more than 1.2x the quote" (no ML)
    results.append(evaluate("Rule: amount > 1.2 x quote", yte,
                            (Xte["amount_ratio"].values > 1.2).astype(float)))

    # 2) Hard baseline: logistic regression on the raw amount only
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    lr.fit(Xtr[["amount_pkr"]], ytr)
    results.append(evaluate("Baseline: LogReg (amount only)", yte, lr.predict_proba(Xte[["amount_pkr"]])[:, 1]))

    # 3) MAIN MODEL: gradient boosting on all features
    gbm = new_gbm().fit(Xtr, ytr)
    p_main = gbm.predict_proba(Xte)[:, 1]
    results.append(evaluate("MAIN: Gradient Boosting (all features)", yte, p_main))

    # 4) Ablation A: no quote features (still sees the service's normal price range)
    cols_hard = [c for c in FEATURE_COLUMNS if c not in QUOTE_FEATURES]
    gbm_hard = new_gbm().fit(Xtr[cols_hard], ytr)
    results.append(evaluate("Ablation A: GBM without quote features", yte,
                            gbm_hard.predict_proba(Xte[cols_hard])[:, 1]))

    # 5) Ablation B (hardest): no price reference at all -> amount, method, channel, time only
    PRICE_REF = QUOTE_FEATURES + ["amount_vs_service_max", "over_service_max"]
    cols_hardest = [c for c in FEATURE_COLUMNS if c not in PRICE_REF]
    gbm_hardest = new_gbm().fit(Xtr[cols_hardest], ytr)
    results.append(evaluate("Ablation B: GBM without ANY price reference", yte,
                            gbm_hardest.predict_proba(Xte[cols_hardest])[:, 1]))

    # Stability check on the main model
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(new_gbm(), X, y, cv=cv, scoring="average_precision")
    log.info("5-fold CV PR-AUC: %s", np.round(cv_scores, 3))

    # Which features matter? (permutation importance on the test set)
    imp = permutation_importance(gbm, Xte, yte, scoring="average_precision",
                                 n_repeats=10, random_state=SEED)
    top = sorted(zip(FEATURE_COLUMNS, imp.importances_mean), key=lambda t: -t[1])[:6]
    top = [(n, round(float(v), 4)) for n, v in top]
    log.info("top features: %s", top)

    # Charts
    plt.figure(figsize=(6, 4.5))
    for name, s in [("Main GBM", p_main), ("LogReg amount-only", lr.predict_proba(Xte[["amount_pkr"]])[:, 1]),
                    ("Ablation A (no quote)", gbm_hard.predict_proba(Xte[cols_hard])[:, 1]),
                    ("Ablation B (no price ref)", gbm_hardest.predict_proba(Xte[cols_hardest])[:, 1])]:
        pr, rc, _ = precision_recall_curve(yte, s)
        plt.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(yte, s):.2f})")
    plt.axhline(yte.mean(), ls="--", c="grey", label=f"Random ({yte.mean():.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall on held-out test")
    plt.legend(); plt.tight_layout()
    plt.savefig(ROOT / "docs" / "pr_curve.png", dpi=150); plt.close()

    metrics = {
        "split": {"train_rows": int(len(Xtr)), "train_fraud": int(ytr.sum()),
                  "test_rows": int(len(Xte)), "test_fraud": int(yte.sum()),
                  "test_period_start": str(df["paid_at"].iloc[cut])},
        "results": results,
        "cv_pr_auc_mean": round(float(cv_scores.mean()), 4),
        "cv_pr_auc_std": round(float(cv_scores.std()), 4),
        "top_features": top,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": gbm, "columns": FEATURE_COLUMNS}, MODEL_PATH)
    log.info("saved model -> %s and metrics -> %s", MODEL_PATH, METRICS_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
