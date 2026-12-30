"""Simple EDA, preprocessing, model training, evaluation, and cost threshold script."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUM_COLS = [
    "amount_pkr", "quantity_units", "seasonal_credit_limit_pkr",
    "cumulative_seasonal_credit_pkr", "credit_utilization_ratio",
    "member_avg_amount_pkr", "tx_hour", "tx_month", "amount_to_avg",
]
CAT_COLS = ["item_category", "crop_season", "tehsil", "payment_channel"]
BOOL_COLS = ["is_sowing_window", "is_duplicate_invoice", "is_new_field_agent", "is_after_hours"]


def add_time_features(df):
    """Extract simple hour, month, and ratio features without leakage."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["tx_hour"] = ts.dt.hour
    out["tx_month"] = ts.dt.month
    out["amount_to_avg"] = out["amount_pkr"] / out["member_avg_amount_pkr"].replace(0, 1.0)
    for col in BOOL_COLS:
        out[col] = out[col].astype(int)
    return out


def run_eda_and_plots(df, fig_dir):
    """Check data quality with assertions and save 4 EDA plots (Emerald & Amber theme)."""
    assert len(df) >= 20000, "Need at least 20,000 rows"
    assert df["member_id"].nunique() >= 100, "Need at least 100 members"
    assert df.isna().sum().sum() == 0, "Missing values found"
    assert 0.01 <= df["is_fraud"].mean() <= 0.03, "Fraud rate must be 1%-3%"

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "serif"
    work = add_time_features(df)

    # Plot 1: Class balance
    fig, ax = plt.subplots(figsize=(6.2, 4))
    work["is_fraud"].value_counts().plot(kind="bar", color=["#14532D", "#B45309"], ax=ax)
    ax.set_xticklabels(["Legitimate (0)", "Fraud (1)"], rotation=0)
    ax.set_title("Class Balance (20,000 Credit Transactions)", fontweight="bold", color="#14532D")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(fig_dir / "fig1_class_balance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Fraud patterns
    fig, ax = plt.subplots(figsize=(7, 4))
    work[work["is_fraud"] == 1]["fraud_pattern"].value_counts().plot(kind="barh", color="#B45309", ax=ax)
    ax.set_title("Scenario 3 Compulsory Fraud Patterns", fontweight="bold", color="#14532D")
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(fig_dir / "fig2_fraud_patterns.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Fraud rate by category
    fig, ax = plt.subplots(figsize=(7, 4))
    (work.groupby("item_category")["is_fraud"].mean() * 100).plot(kind="bar", color="#0F766E", ax=ax)
    ax.set_ylabel("Fraud Rate (%)")
    ax.set_title("Fraud Rate (%) by Agri-Input Category", fontweight="bold", color="#14532D")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(fig_dir / "fig3_fraud_by_category.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: Fraud rate by hour
    fig, ax = plt.subplots(figsize=(7, 4))
    (work.groupby("tx_hour")["is_fraud"].mean() * 100).plot(marker="o", color="#14532D", linewidth=2, ax=ax)
    ax.set_ylabel("Fraud Rate (%)")
    ax.set_title("Fraud Rate (%) by Hour of Day", fontweight="bold", color="#14532D")
    ax.grid(True, alpha=0.25)
    fig.savefig(fig_dir / "fig4_fraud_by_hour.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def evaluate(name, y_true, y_pred, y_score):
    """Return metrics dictionary for one model."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "pr_auc": round(average_precision_score(y_true, y_score), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "transactions.csv")
    run_eda_and_plots(df, root / "reports" / "figures")

    feat_df = add_time_features(df)
    X = feat_df[NUM_COLS + CAT_COLS + BOOL_COLS]
    y = feat_df["is_fraud"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("bool", "passthrough", BOOL_COLS),
    ])

    models = [
        ("Baseline: Majority", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression (Default)", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("Logistic Regression (Balanced)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ("Random Forest (Balanced)", RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ]

    results = []
    best_pipe, best_prob = None, None
    for name, clf in models:
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test) if "Baseline" in name else (prob >= 0.5).astype(int)
        results.append(evaluate(name, y_test, pred, prob))
        if name == "Random Forest (Balanced)":
            best_pipe, best_prob = pipe, prob

    # Anomaly detector: Isolation Forest
    X_tr_enc = prep.fit_transform(X_train)
    X_te_enc = prep.transform(X_test)
    iso = IsolationForest(contamination=0.022, random_state=SEED, n_jobs=-1)
    iso.fit(X_tr_enc)
    iso_score = -iso.decision_function(X_te_enc)
    iso_pred = (iso.predict(X_te_enc) == -1).astype(int)
    results.append(evaluate("Isolation Forest (Anomaly)", y_test, iso_pred, iso_score))

    res_df = pd.DataFrame(results)
    res_df.to_csv(root / "reports" / "model_results.csv", index=False)
    print("\n=== Held-Out Test Results ===")
    print(res_df.to_string(index=False))

    # Cost-based threshold selection (Missed Fraud = 35,000 PKR, False Block = 4,500 PKR)
    best_thr, min_cost = 0.50, float("inf")
    for thr in np.round(np.arange(0.20, 0.85, 0.05), 2):
        tn, fp, fn, tp = confusion_matrix(y_test, (best_prob >= thr).astype(int)).ravel()
        cost = fn * 35000 + fp * 4500
        if cost < min_cost:
            min_cost, best_thr = cost, float(thr)

    print(f"\nOptimal Block Threshold: {best_thr:.2f} (Min Cost: {min_cost:,.0f} PKR)")
    (root / "models").mkdir(exist_ok=True)
    joblib.dump({
        "model": best_pipe,
        "feature_cols": NUM_COLS + CAT_COLS + BOOL_COLS,
        "review_threshold": round(max(0.20, best_thr - 0.20), 2),
        "block_threshold": best_thr,
    }, root / "models" / "fraud_model.joblib")


if __name__ == "__main__":
    main()
