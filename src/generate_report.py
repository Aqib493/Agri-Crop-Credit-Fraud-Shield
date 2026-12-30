"""Generate the PDF report in Emerald Forest & Warm Amber theme (Serif typography)."""

from pathlib import Path
import subprocess
import sys
import textwrap

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rules import RULES_TABLE  # noqa: E402

PRIMARY = "#14532D"   # Deep Forest Green
ACCENT = "#B45309"    # Warm Amber Gold
SOFT_BG = "#F0FDF4"   # Soft Mint Tint
TEXT_DARK = "#1E293B"
MUTED = "#475569"

plt.rcParams["font.family"] = "serif"


def _git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    except Exception:
        return "local-dev"


def _footer(fig, page_num):
    fig.text(0.5, 0.025, f"DS-505 Data Mining  |  Scenario 3: Agri-Input Cooperative Store  |  Page {page_num}",
             ha="center", fontsize=8, color=MUTED, family="serif")


def _add_text_page(pdf, title, sections, page_num):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.07, 0.06, 0.86, 0.89])
    ax.axis("off")

    # Header bar
    ax.add_patch(patches.Rectangle((0, 0.945), 1.0, 0.045, facecolor=SOFT_BG, edgecolor=PRIMARY, linewidth=1.2))
    ax.text(0.02, 0.967, title, fontsize=13.5, fontweight="bold", color=PRIMARY, va="center", family="serif")

    y = 0.915
    for heading, body in sections:
        ax.text(0.0, y, heading, fontsize=11, fontweight="bold", color=ACCENT, va="top", family="serif")
        y -= 0.024
        wrapped = "\n".join(textwrap.fill(line, width=90) if line.strip() else "" for line in body.splitlines())
        ax.text(0.0, y, wrapped, fontsize=9.3, color=TEXT_DARK, va="top", family="serif", linespacing=1.42)
        n_lines = wrapped.count("\n") + 1
        y -= 0.0185 * n_lines + 0.024

    _footer(fig, page_num)
    pdf.savefig(fig)
    plt.close(fig)


def _add_table_page(pdf, title, subtitle, df, page_num, font_size=7.4):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.05, 0.06, 0.90, 0.89])
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0, 0.945), 1.0, 0.045, facecolor=SOFT_BG, edgecolor=PRIMARY, linewidth=1.2))
    ax.text(0.02, 0.967, title, fontsize=13.5, fontweight="bold", color=PRIMARY, va="center", family="serif")
    ax.text(0.0, 0.925, subtitle, fontsize=9.2, color=MUTED, va="top", family="serif", style="italic")

    tax = fig.add_axes([0.05, 0.09, 0.90, 0.79])
    tax.axis("off")
    tbl = tax.table(cellText=df.astype(str).values, colLabels=df.columns.tolist(), loc="upper center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, 1.45)

    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(PRIMARY)
            cell.set_text_props(color="white", fontweight="bold", family="serif")
        elif r % 2 == 0:
            cell.set_facecolor(SOFT_BG)
        cell.set_edgecolor("#CBD5E1")

    _footer(fig, page_num)
    pdf.savefig(fig)
    plt.close(fig)


def _add_figures_page(pdf, title, img_items, page_num):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    hdr = fig.add_axes([0.06, 0.91, 0.88, 0.045])
    hdr.axis("off")
    hdr.add_patch(patches.Rectangle((0, 0), 1, 1, facecolor=SOFT_BG, edgecolor=PRIMARY, linewidth=1.2))
    hdr.text(0.02, 0.5, title, fontsize=13, fontweight="bold", color=PRIMARY, va="center", family="serif")

    for idx, (img_path, caption) in enumerate(img_items):
        top = 0.50 if idx == 0 else 0.09
        ax = fig.add_axes([0.08, top, 0.84, 0.37])
        ax.imshow(mpimg.imread(img_path))
        ax.axis("off")
        fig.text(0.5, top - 0.022, caption, ha="center", fontsize=8.8, style="italic", color=MUTED, family="serif")

    _footer(fig, page_num)
    pdf.savefig(fig)
    plt.close(fig)


def generate_pdf_report(out_pdf):
    git_hash = _git_hash()
    results_df = pd.read_csv(ROOT_DIR / "reports" / "model_results.csv")
    rules_df = pd.DataFrame(RULES_TABLE, columns=["Rule", "Condition", "Action", "Reason", "FP Risk"])

    dd_rows = [
        ("transaction_id", "string", "Unique transaction ID", "TXN-00001", "identifier"),
        ("timestamp", "timestamp", "Date & time of credit sale", "2025-11-15 10:00:00", "feature"),
        ("member_id", "string", "Farmer cooperative member ID", "MEM-001", "identifier"),
        ("invoice_no", "string", "Store invoice reference", "INV-01000", "identifier"),
        ("item_category", "categorical", "Seed, Fertilizer, Pesticide, Herbicide, Equipment", "Fertilizer", "feature"),
        ("crop_season", "categorical", "Rabi_Sowing, Kharif_Sowing, Off_Season", "Rabi_Sowing", "feature"),
        ("tehsil", "categorical", "Multan, Shujabad, Jalalpur, Lodhran", "Multan", "feature"),
        ("payment_channel", "categorical", "Coop_Counter, Field_Agent, Mobile_App", "Coop_Counter", "feature"),
        ("amount_pkr", "numeric", "Credit sale amount in PKR", "24500.0", "feature"),
        ("quantity_units", "numeric", "Units/bags purchased", "5", "feature"),
        ("seasonal_credit_limit_pkr", "numeric", "Approved seasonal credit limit", "150000.0", "feature"),
        ("cumulative_seasonal_credit_pkr", "numeric", "Running seasonal credit used", "82000.0", "feature"),
        ("credit_utilization_ratio", "numeric", "Cumulative credit / seasonal limit", "0.5467", "feature"),
        ("member_avg_amount_pkr", "numeric", "Member historical average amount", "21000.0", "feature"),
        ("is_sowing_window", "boolean", "True during Rabi/Kharif sowing months", "True", "feature"),
        ("is_duplicate_invoice", "boolean", "True if invoice repeats", "False", "feature"),
        ("is_new_field_agent", "boolean", "True if agent onboarded < 30 days", "False", "feature"),
        ("is_after_hours", "boolean", "True if outside 08:00-18:00", "False", "feature"),
        ("is_fraud", "integer (0/1)", "Target label (1=Fraud, 0=Legitimate)", "0", "label"),
        ("fraud_pattern", "categorical", "Pattern tag (legitimate or 3 fraud types)", "legitimate", "metadata"),
    ]
    dd_df = pd.DataFrame(dd_rows, columns=["Column", "Type", "Description", "Example", "Role"])

    with PdfPages(out_pdf) as pdf:
        # Page 1: Cover Page (Left Emerald Bar + Boxed Metadata)
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.add_patch(patches.Rectangle((0, 0), 0.06, 1.0, facecolor=PRIMARY))
        ax.add_patch(patches.Rectangle((0.06, 0), 0.012, 1.0, facecolor=ACCENT))

        ax.text(0.14, 0.82, "MNS UNIVERSITY OF AGRICULTURE, MULTAN", fontsize=13, fontweight="bold", color=PRIMARY, family="serif")
        ax.text(0.14, 0.785, "Department of Computer Science  |  DS-505 Data Mining", fontsize=11, color=MUTED, family="serif")
        ax.plot([0.14, 0.90], [0.755, 0.755], color=ACCENT, linewidth=2)

        ax.text(0.14, 0.64, "Fraud & Suspicious Transaction\nDetection System", fontsize=22, fontweight="bold", color=TEXT_DARK, family="serif", linespacing=1.3)
        ax.text(0.14, 0.52, "Scenario 3: Agri-Input Cooperative Store (Credit Sales)", fontsize=14, fontweight="bold", color=ACCENT, family="serif")

        ax.add_patch(patches.FancyBboxPatch((0.14, 0.25), 0.74, 0.17, boxstyle="round,pad=0.02", facecolor=SOFT_BG, edgecolor=PRIMARY, linewidth=1.2))
        ax.text(
            0.17, 0.37,
            f"Roll No: <Roll-No>   |   Random Seed: 42   |   Dataset: 20,000 Transactions\n"
            f"Git Commit: {git_hash}   |   Level 2 Option A: Streamlit Dashboard\n"
            f"Tech Stack: Python, pandas, scikit-learn, Streamlit, pytest",
            fontsize=10.5, color=TEXT_DARK, family="serif", linespacing=1.7, va="top",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Introduction & Scenario
        _add_text_page(
            pdf,
            "1. Introduction, Scenario 3 & Data Generation",
            [
                ("1.1 Business Scenario",
                 "Agricultural input cooperatives in Multan, Shujabad, Jalalpur, and Lodhran provide seasonal credit to farmer members for seeds, fertilizers, pesticides, and equipment. Detecting credit fraud early protects cooperative funds while avoiding unfair delays for genuine farmers."),
                ("1.2 Compulsory Scenario 3 Fraud Patterns",
                 "1. Credit Purchase Above Seasonal Limit: Cumulative seasonal credit exceeds the member's approved limit (1.04x to 1.80x).\n"
                 "2. Duplicate Invoice: Re-submission of an existing invoice reference number and amount.\n"
                 "3. Purchases Outside Sowing Season: High-value Seed/Fertilizer credit purchases during off-season months (Feb, Mar, Aug, Sep, Oct)."),
                ("1.3 Non-Triviality & Dataset Size",
                 "The seeded generator (src/generator.py, seed=42) produces 20,000 transactions across 150 farmer members with a 2.20% fraud rate (440 fraud, 19,560 legitimate). About 15% of fraud cases are subtle, and 3% of legitimate orders are large bulk purchases, ensuring the task is realistic and non-trivial."),
                ("1.4 Public Benchmark Dataset (Licence Cited)",
                 "The same preprocessing and imbalanced-classification workflow is compatible with the public ULB Credit Card Fraud Detection benchmark (Dal Pozzolo et al., 2015), licensed under Open Data Commons Open Database License (ODbL v1.0)."),
            ],
            page_num=2,
        )

        # Page 3: Data Dictionary
        _add_table_page(
            pdf,
            "2. Complete Data Dictionary (20 Columns)",
            "Generated by src/generator.py and saved to data/transactions.csv (20,000 rows).",
            dd_df,
            page_num=3,
            font_size=6.8,
        )

        # Page 4: EDA Plots 1 & 2
        _add_figures_page(
            pdf,
            "3. Exploratory Data Analysis — Class Balance & Fraud Patterns",
            [
                (ROOT_DIR / "reports" / "figures" / "fig1_class_balance.png",
                 "Figure 1: Class balance across 20,000 transactions (97.80% legitimate vs. 2.20% fraud)."),
                (ROOT_DIR / "reports" / "figures" / "fig2_fraud_patterns.png",
                 "Figure 2: Distribution of the 3 compulsory Scenario 3 fraud patterns."),
            ],
            page_num=4,
        )

        # Page 5: EDA Plots 3 & 4
        _add_figures_page(
            pdf,
            "3. Exploratory Data Analysis — Category & Hourly Risk",
            [
                (ROOT_DIR / "reports" / "figures" / "fig3_fraud_by_category.png",
                 "Figure 3: Seed and Fertilizer show higher fraud rates due to off-season sowing fraud."),
                (ROOT_DIR / "reports" / "figures" / "fig4_fraud_by_hour.png",
                 "Figure 4: After-hours transactions exhibit elevated fraud risk compared to 08:00-17:59."),
            ],
            page_num=5,
        )

        # Page 6: Model Results Table
        _add_table_page(
            pdf,
            "4. Preprocessing & Held-Out Test Set Evaluation",
            "Stratified 80/20 split (n_test = 4,000, 88 fraud). StandardScaler + OneHotEncoder fit on train only (zero leakage).",
            results_df,
            page_num=6,
            font_size=8.0,
        )

        # Page 7: Business Rules Table
        _add_table_page(
            pdf,
            "5. Cooperative Business Rules (6 Rules)",
            "Combined with Random Forest (Balanced) probability in src/rules.py to output Approve / Review / Block.",
            rules_df,
            page_num=7,
            font_size=7.2,
        )

        # Page 8: Cost Analysis, Dashboard, Tests, Ethics, AI Declaration
        _add_text_page(
            pdf,
            "6. Cost Logic, Level 2 Dashboard, Tests & Ethics",
            [
                ("6.1 Cost-Based Decision Logic",
                 "Missed Fraud (FN) costs ~35,000 PKR; False Block (FP) costs ~4,500 PKR; Manual Review costs ~600 PKR. Threshold sweep on held-out data minimized total cost at Block threshold = 0.55 (Review threshold = 0.35)."),
                ("6.2 Level 2 Option A — Streamlit Dashboard (src/app.py)",
                 "Built an Emerald & Warm Amber themed Streamlit dashboard with 3 sections: Batch CSV Scoring (with hourly & category charts), Single Transaction Check, and Business Rules table."),
                ("6.3 Verification & Unit Tests (5/5 Pytest Passed)",
                 "tests/test_project.py verifies: (1) >=20,000 rows, >=100 members, 1-3% fraud, 3 compulsory patterns; (2) seed=42 reproducibility; (3) business rule triggers; (4) Approve/Review/Block logic; (5) end-to-end predict.py CSV scoring."),
                ("6.4 Ethics, Fairness & Limitations",
                 "Blocking genuine farmers during sowing windows risks crop yield loss. Routing medium-risk cases to 'Review' prevents unfair blocks. Limitations include synthetic data assumptions and reliance on accurate member credit limits."),
                ("6.5 AI-Tool Declaration & References",
                 "AI Assistant: Antigravity (Google DeepMind) assisted with code simplification, unit tests, and PDF layout. References: Dal Pozzolo et al. (2015) ULB Credit Card Fraud Dataset (ODbL v1.0); Scikit-learn (Pedregosa et al., 2011)."),
            ],
            page_num=8,
        )


if __name__ == "__main__":
    out = ROOT_DIR / "reports" / "DS505_Scenario3_Report.pdf"
    generate_pdf_report(out)
    print(f"Generated PDF report -> {out}")
