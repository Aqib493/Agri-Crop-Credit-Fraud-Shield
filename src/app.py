"""Streamlit Dashboard (Level 2 Option A) — Emerald Forest & Warm Amber Theme."""

from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generator import CATEGORIES, CHANNELS, TEHSILS  # noqa: E402
from pipeline import add_time_features  # noqa: E402
from predict import score_csv  # noqa: E402
from rules import RULES_TABLE, make_decision  # noqa: E402

MODEL_PATH = ROOT_DIR / "models" / "fraud_model.joblib"

st.set_page_config(page_title="Agri-Crop Fraud Shield | DS-505", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(120deg, #14532D 0%, #0F766E 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1rem;
        border-left: 6px solid #F59E0B;
    }
    .hero-box h2 { margin: 0; font-size: 1.6rem; color: #FFFFFF; }
    .hero-box p { margin: 0.25rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }
    </style>
    <div class="hero-box">
        <h2>🌿 Agri-Crop Credit Fraud Shield</h2>
        <p>MNS University of Agriculture Multan </p>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle = joblib.load(MODEL_PATH)

page = st.sidebar.radio(
    "Navigation",
    ["Batch CSV Scoring", "Single Transaction Check", "Business Rules"],
)
st.sidebar.markdown("---")
st.sidebar.info(f"Review Threshold: **{bundle['review_threshold']:.2f}**\n\nBlock Threshold: **{bundle['block_threshold']:.2f}**")

if page == "Batch CSV Scoring":
    uploaded = st.file_uploader("Upload Transaction CSV (defaults to 20,000-row dataset)", type=["csv"])
    default_csv = ROOT_DIR / "data" / "transactions.csv"
    df = pd.read_csv(uploaded) if uploaded else pd.read_csv(default_csv)

    scored = score_csv(df, MODEL_PATH)
    scored["hour"] = pd.to_datetime(scored["timestamp"]).dt.hour

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(scored):,}")
    c2.metric("Approved", f"{int((scored['decision'] == 'Approve').sum()):,}")
    c3.metric("Manual Review", f"{int((scored['decision'] == 'Review').sum()):,}")
    c4.metric("Blocked", f"{int((scored['decision'] == 'Block').sum()):,}")

    flagged = scored[scored["decision"].isin(["Review", "Block"])]
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Flagged Transactions by Hour")
        st.bar_chart(flagged.groupby("hour").size().reindex(range(24), fill_value=0), color="#14532D")
    with col_b:
        st.subheader("Flagged Transactions by Category")
        st.bar_chart(flagged.groupby("item_category").size(), color="#B45309")

    st.subheader("Scored Ledger Preview (Top 100)")
    st.dataframe(
        scored[["transaction_id", "item_category", "amount_pkr", "credit_utilization_ratio", "fraud_score", "decision", "reason"]].head(100),
        use_container_width=True,
    )

elif page == "Single Transaction Check":
    st.subheader("Evaluate a Single Credit Sale")
    with st.form("single_tx"):
        a, b = st.columns(2)
        with a:
            month = st.slider("Month", 1, 12, 11)
            hour = st.slider("Hour", 0, 23, 11)
            category = st.selectbox("Item Category", CATEGORIES)
            tehsil = st.selectbox("Tehsil", TEHSILS)
            channel = st.selectbox("Channel", CHANNELS)
        with b:
            amount = st.number_input("Amount (PKR)", 1000.0, 500000.0, 25000.0, 500.0)
            limit = st.number_input("Seasonal Limit (PKR)", 20000.0, 500000.0, 150000.0, 5000.0)
            cum_credit = st.number_input("Cumulative Credit (PKR)", 0.0, 800000.0, 60000.0, 5000.0)
            avg_amt = st.number_input("Member Avg Amount (PKR)", 1000.0, 200000.0, 20000.0, 1000.0)
            is_dup = st.checkbox("Duplicate Invoice?")
            is_new_agent = st.checkbox("New Field Agent?")
        submitted = st.form_submit_button("Run Fraud Check")

    if submitted:
        is_sowing = month in {4, 5, 6, 11, 12}
        season = "Rabi_Sowing" if month in {11, 12} else ("Kharif_Sowing" if month in {4, 5, 6} else "Off_Season")
        tx = {
            "timestamp": f"2025-{month:02d}-15 {hour:02d}:00:00",
            "item_category": category,
            "crop_season": season,
            "tehsil": tehsil,
            "payment_channel": channel,
            "amount_pkr": amount,
            "quantity_units": max(1, int(round(amount / 4500.0))),
            "seasonal_credit_limit_pkr": limit,
            "cumulative_seasonal_credit_pkr": cum_credit,
            "credit_utilization_ratio": round(cum_credit / limit, 4),
            "member_avg_amount_pkr": avg_amt,
            "is_sowing_window": is_sowing,
            "is_duplicate_invoice": is_dup,
            "is_new_field_agent": is_new_agent,
            "is_after_hours": hour < 8 or hour >= 18,
        }
        feat_df = add_time_features(pd.DataFrame([tx]))[bundle["feature_cols"]]
        score = float(bundle["model"].predict_proba(feat_df)[0, 1])
        dec, reason = make_decision(score, tx, bundle["review_threshold"], bundle["block_threshold"])

        if dec == "Approve":
            st.success(f"Decision: **{dec}** | ML Fraud Score: `{score:.3f}`")
        elif dec == "Review":
            st.warning(f"Decision: **{dec}** | ML Fraud Score: `{score:.3f}`")
        else:
            st.error(f"Decision: **{dec}** | ML Fraud Score: `{score:.3f}`")
        st.write(f"**Reason:** {reason}")

else:
    st.subheader("Active Cooperative Business Rules (6 Rules)")
    st.table(pd.DataFrame(RULES_TABLE, columns=["Rule", "Condition", "Action", "Reason", "FP Risk"]))
