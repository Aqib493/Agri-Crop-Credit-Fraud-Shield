"""Simple pytest unit tests for DS-505 Scenario 3 project."""

from pathlib import Path
import sys
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from generator import generate_data  # noqa: E402
from predict import score_csv  # noqa: E402
from rules import evaluate_rules, make_decision  # noqa: E402


def _clean_tx():
    return {
        "credit_utilization_ratio": 0.45,
        "is_duplicate_invoice": False,
        "is_sowing_window": True,
        "item_category": "Fertilizer",
        "amount_pkr": 20000.0,
        "member_avg_amount_pkr": 20000.0,
        "is_after_hours": False,
        "is_new_field_agent": False,
        "payment_channel": "Coop_Counter",
    }


def test_generator_requirements():
    df = generate_data(n_rows=20000, n_members=150, fraud_rate=0.022, seed=42)
    assert len(df) >= 20000
    assert df["member_id"].nunique() >= 100
    assert 0.01 <= df["is_fraud"].mean() <= 0.03
    assert {"credit_above_limit", "duplicate_invoice", "outside_sowing_season"}.issubset(set(df["fraud_pattern"]))


def test_generator_seed_reproducible():
    df1 = generate_data(n_rows=20000, seed=42)
    df2 = generate_data(n_rows=20000, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_rules_trigger_on_fraud_patterns():
    assert evaluate_rules(_clean_tx()) == []
    assert any(a == "Block" for a, _ in evaluate_rules({**_clean_tx(), "credit_utilization_ratio": 1.15}))
    assert any(a == "Block" for a, _ in evaluate_rules({**_clean_tx(), "is_duplicate_invoice": True}))
    assert any(a == "Review" for a, _ in evaluate_rules({**_clean_tx(), "is_sowing_window": False, "item_category": "Seed", "amount_pkr": 35000.0}))


def test_decision_outputs():
    tx = _clean_tx()
    assert make_decision(0.05, tx, 0.25, 0.50)[0] == "Approve"
    assert make_decision(0.30, tx, 0.25, 0.50)[0] == "Review"
    assert make_decision(0.65, tx, 0.25, 0.50)[0] == "Block"


def test_predict_csv_scoring():
    model_path = ROOT_DIR / "models" / "fraud_model.joblib"
    sample_path = ROOT_DIR / "data" / "sample_transactions.csv"
    out = score_csv(pd.read_csv(sample_path).head(15), model_path)
    assert len(out) == 15
    assert {"fraud_score", "decision", "reason"}.issubset(out.columns)
    assert set(out["decision"]).issubset({"Approve", "Review", "Block"})
