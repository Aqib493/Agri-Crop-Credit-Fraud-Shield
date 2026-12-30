"""Generate the simple top-to-bottom Jupyter notebook for Scenario 3."""

import json
from pathlib import Path


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.splitlines()]}


def _code(code):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in code.splitlines()]}


def build_notebook(out_path):
    cells = [
        _md("# DS-505 Scenario 3: Agri-Input Cooperative Credit Fraud Detection\nSeed = `42` | Dataset = `20,000` transactions"),
        _code("import sys\nfrom pathlib import Path\nimport pandas as pd\n\nROOT = Path('..').resolve()\nsys.path.insert(0, str(ROOT / 'src'))\n\nfrom generator import generate_data, SEED\nfrom pipeline import run_eda_and_plots, main as run_pipeline\nfrom predict import score_csv\nfrom rules import RULES_TABLE"),
        _md("## 1. Generate 20,000-Row Dataset"),
        _code("df = generate_data(n_rows=20000, n_members=150, fraud_rate=0.022, seed=SEED)\ndf.to_csv(ROOT / 'data' / 'transactions.csv', index=False)\nprint(df.shape, 'Fraud rate:', round(df['is_fraud'].mean()*100, 2), '%')\ndisplay(df['fraud_pattern'].value_counts())"),
        _md("## 2. EDA Assertions & Plots"),
        _code("run_eda_and_plots(df, ROOT / 'reports' / 'figures')\nprint('EDA assertions passed and 4 plots saved.')"),
        _md("## 3. Train Models & Cost-Based Threshold"),
        _code("run_pipeline()\ndisplay(pd.read_csv(ROOT / 'reports' / 'model_results.csv'))"),
        _md("## 4. Business Rules & Batch Scoring"),
        _code("display(pd.DataFrame(RULES_TABLE, columns=['Rule', 'Condition', 'Action', 'Reason', 'FP Risk']))\nscored = score_csv(df.head(20), ROOT / 'models' / 'fraud_model.joblib')\ndisplay(scored[['transaction_id', 'item_category', 'amount_pkr', 'fraud_score', 'decision', 'reason']])"),
    ]
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "notebooks" / "DS505_Scenario3_Agri_Fraud_Detection.ipynb"
    build_notebook(out)
    print(f"Created notebook -> {out}")
