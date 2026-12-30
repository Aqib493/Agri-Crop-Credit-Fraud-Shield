"""Simple CLI script to score new transactions and write Approve/Review/Block decisions."""

import argparse
from pathlib import Path
import sys
import joblib
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import add_time_features  # noqa: E402
from rules import make_decision  # noqa: E402


def score_csv(df, model_path):
    """Score a DataFrame and return it with fraud_score, decision, and reason."""
    bundle = joblib.load(model_path)
    feat_df = add_time_features(df)
    probs = bundle["model"].predict_proba(feat_df[bundle["feature_cols"]])[:, 1]

    decisions, reasons = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        dec, reason = make_decision(float(probs[i]), row, bundle["review_threshold"], bundle["block_threshold"])
        decisions.append(dec)
        reasons.append(reason)

    out = df.copy()
    out["fraud_score"] = probs.round(4)
    out["decision"] = decisions
    out["reason"] = reasons
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=root / "data" / "sample_transactions.csv")
    parser.add_argument("--output", type=Path, default=root / "data" / "scored_transactions.csv")
    parser.add_argument("--model", type=Path, default=root / "models" / "fraud_model.joblib")
    args = parser.parse_args()

    scored = score_csv(pd.read_csv(args.input), args.model)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored)} rows -> {args.output}")
    print(scored["decision"].value_counts())
