"""Simple Scenario 3 data generator: Agri-input cooperative store (credit sales)."""

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
CATEGORIES = ["Seed", "Fertilizer", "Pesticide", "Herbicide", "Equipment"]
SEASONS = ["Rabi_Sowing", "Kharif_Sowing", "Off_Season"]
TEHSILS = ["Multan", "Shujabad", "Jalalpur", "Lodhran"]
CHANNELS = ["Coop_Counter", "Field_Agent", "Mobile_App"]


def generate_data(n_rows=20000, n_members=150, fraud_rate=0.022, seed=SEED):
    """Generate a seeded synthetic dataset for Scenario 3."""
    rng = np.random.default_rng(seed)

    # Create 150 farmer member profiles
    member_ids = [f"MEM-{i:03d}" for i in range(1, n_members + 1)]
    member_limits = rng.integers(50000, 300000, size=n_members).astype(float)
    member_avgs = (member_limits * rng.uniform(0.10, 0.20, size=n_members)).round(-1)
    member_tehsil = rng.choice(TEHSILS, size=n_members)

    start_dt = datetime(2025, 1, 1, 8, 0)
    n_fraud = int(n_rows * fraud_rate)
    fraud_idx = set(rng.choice(n_rows, size=n_fraud, replace=False))
    patterns = ["credit_above_limit", "duplicate_invoice", "outside_sowing_season"]

    rows = []
    cum_credit = np.zeros(n_members)
    recent_invoices = []

    for i in range(n_rows):
        m = int(rng.integers(0, n_members))
        limit = float(member_limits[m])
        avg_amt = float(member_avgs[m])

        # Periodic partial repayment so legitimate members don't stay maxed out
        if cum_credit[m] > limit * 0.90 and i not in fraud_idx:
            cum_credit[m] *= 0.30

        month = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]))
        day = int(rng.integers(1, 29))
        hour = int(rng.integers(8, 18)) if rng.random() < 0.9 else int(rng.choice([6, 7, 19, 20, 21]))
        ts = datetime(2025, month, day, hour, int(rng.integers(0, 60)))

        is_sowing = month in {4, 5, 6, 11, 12}
        season = "Rabi_Sowing" if month in {11, 12} else ("Kharif_Sowing" if month in {4, 5, 6} else "Off_Season")
        category = str(rng.choice(CATEGORIES))
        channel = str(rng.choice(CHANNELS, p=[0.6, 0.25, 0.15]))
        invoice_no = f"INV-{i + 1000:05d}"
        is_dup_inv = False
        is_new_agent = bool(channel == "Field_Agent" and rng.random() < 0.10)
        is_after_hours = hour < 8 or hour >= 18

        is_fraud = 1 if i in fraud_idx else 0
        pattern = "legitimate"

        if not is_fraud:
            # 3% of legitimate orders are large bulk orders (non-trivial overlap)
            mult = rng.uniform(2.2, 3.2) if rng.random() < 0.03 else rng.uniform(0.5, 1.4)
            amount = round(float(avg_amt * mult), -1)
        else:
            pattern = str(rng.choice(patterns))
            subtle = rng.random() < 0.15  # 15% subtle fraud cases
            if pattern == "credit_above_limit":
                target = limit * (rng.uniform(1.04, 1.15) if subtle else rng.uniform(1.20, 1.80))
                amount = round(float(max(avg_amt * 1.5, target - cum_credit[m])), -1)
                channel = str(rng.choice(["Field_Agent", "Mobile_App"]))
            elif pattern == "duplicate_invoice":
                if recent_invoices:
                    invoice_no, amount, category = recent_invoices[-1]
                else:
                    amount = round(float(avg_amt * 1.6), -1)
                is_dup_inv = True
            else:  # outside_sowing_season
                off_m = int(rng.choice([2, 3, 8, 9, 10]))
                ts = ts.replace(month=off_m)
                is_sowing = False
                season = "Off_Season"
                category = str(rng.choice(["Seed", "Fertilizer"]))
                amount = round(float(avg_amt * (1.5 if subtle else rng.uniform(2.2, 3.6))), -1)

        cum_credit[m] += amount
        util_ratio = round(cum_credit[m] / limit, 4)
        quantity = max(1, int(round(amount / 4500.0)))

        if not is_fraud:
            recent_invoices.append((invoice_no, amount, category))
            if len(recent_invoices) > 50:
                recent_invoices.pop(0)

        rows.append({
            "transaction_id": f"TXN-{i + 1:05d}",
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "member_id": member_ids[m],
            "invoice_no": invoice_no,
            "item_category": category,
            "crop_season": season,
            "tehsil": str(member_tehsil[m]),
            "payment_channel": channel,
            "amount_pkr": float(amount),
            "quantity_units": quantity,
            "seasonal_credit_limit_pkr": limit,
            "cumulative_seasonal_credit_pkr": round(float(cum_credit[m]), 2),
            "credit_utilization_ratio": util_ratio,
            "member_avg_amount_pkr": avg_amt,
            "is_sowing_window": is_sowing,
            "is_duplicate_invoice": is_dup_inv,
            "is_new_field_agent": is_new_agent,
            "is_after_hours": is_after_hours,
            "is_fraud": is_fraud,
            "fraud_pattern": pattern,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    df = generate_data(n_rows=20000, n_members=150, fraud_rate=0.022, seed=SEED)
    df.to_csv(data_dir / "transactions.csv", index=False)
    sample = pd.concat([df[df["is_fraud"] == 0].head(475), df[df["is_fraud"] == 1].head(25)])
    sample.to_csv(data_dir / "sample_transactions.csv", index=False)
    print(f"Generated {len(df)} rows -> {data_dir / 'transactions.csv'} | Fraud rate: {df['is_fraud'].mean()*100:.2f}%")
    print(df["fraud_pattern"].value_counts())
