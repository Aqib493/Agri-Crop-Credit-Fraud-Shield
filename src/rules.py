"""Business rules (6 rules) and Approve / Review / Block decision logic."""

RULES_TABLE = [
    ("R1: Over Seasonal Limit", "credit_utilization_ratio > 1.05", "Block", "Exceeds 105% seasonal credit limit", "Low-Medium"),
    ("R2: Duplicate Invoice", "is_duplicate_invoice == True", "Block", "Duplicate invoice detected", "Low"),
    ("R3: Off-Season Sowing Input", "not is_sowing_window and category in {Seed, Fertilizer} and amount > 1.5*avg", "Review", "High-value sowing input outside season", "Medium"),
    ("R4: Amount > 3x Average", "amount_pkr > 3.0 * member_avg_amount_pkr", "Review", "Amount exceeds 3x member average", "Medium"),
    ("R5: After-Hours New Agent", "is_after_hours and is_new_field_agent and amount_pkr > 20000", "Review", "After-hours sale by new field agent", "Medium-High"),
    ("R6: Remote High Utilization", "credit_utilization_ratio > 0.95 and payment_channel != 'Coop_Counter'", "Review", "Near-limit credit via remote channel", "Medium"),
]


def evaluate_rules(tx):
    """Return list of (action, reason) for all triggered business rules."""
    hits = []
    if float(tx["credit_utilization_ratio"]) > 1.05:
        hits.append(("Block", "Exceeds 105% seasonal credit limit"))
    if bool(tx["is_duplicate_invoice"]):
        hits.append(("Block", "Duplicate invoice detected"))
    if (not bool(tx["is_sowing_window"])) and tx["item_category"] in {"Seed", "Fertilizer"} and float(tx["amount_pkr"]) > 1.5 * float(tx["member_avg_amount_pkr"]):
        hits.append(("Review", "High-value sowing input outside sowing season"))
    if float(tx["amount_pkr"]) > 3.0 * float(tx["member_avg_amount_pkr"]):
        hits.append(("Review", "Amount exceeds 3x member average"))
    if bool(tx["is_after_hours"]) and bool(tx["is_new_field_agent"]) and float(tx["amount_pkr"]) > 20000:
        hits.append(("Review", "After-hours sale by new field agent"))
    if float(tx["credit_utilization_ratio"]) > 0.95 and tx["payment_channel"] != "Coop_Counter":
        hits.append(("Review", "Near-limit credit via remote channel"))
    return hits


def make_decision(score, tx, review_thr=0.25, block_thr=0.50):
    """Combine ML fraud score and business rules into Approve / Review / Block."""
    hits = evaluate_rules(tx)
    actions = [a for a, _ in hits]
    reasons = [r for _, r in hits]

    if "Block" in actions or score >= block_thr:
        if score >= block_thr:
            reasons.insert(0, f"High ML score ({score:.2f})")
        return "Block", "; ".join(reasons)
    if "Review" in actions or score >= review_thr:
        if score >= review_thr:
            reasons.insert(0, f"Elevated ML score ({score:.2f})")
        return "Review", "; ".join(reasons)
    return "Approve", f"Low risk (score={score:.2f}, no rules triggered)"
