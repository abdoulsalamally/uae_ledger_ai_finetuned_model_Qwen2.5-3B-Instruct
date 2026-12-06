"""
ledger_core.py — shared core for Ledger AI.

Design rule: the MODEL only classifies (account, VAT code, counterparty, needs_review).
This deterministic code builds the journal entry, does all arithmetic, and enforces
double-entry. The model never produces a number that hits the ledger.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
COA = json.loads((HERE / "coa.json").read_text())
ACCOUNTS = {a["code"]: a for a in COA["accounts"]}

BANK, VAT_IN, VAT_OUT, SUSPENSE = "1010", "1210", "2200", "9999"
VAT_RATE = Decimal("0.05")
CENT = Decimal("0.01")

VAT_CODES = {
    "SR": "standard rated 5%, VAT included in amount and recoverable",
    "ZR": "zero rated (e.g. international flights)",
    "EX": "exempt (e.g. bank profit/interest)",
    "OOS": "out of scope / no VAT (salaries, government fees, transfers, foreign services)",
    "NR": "5% VAT charged but NOT recoverable (entertainment) - post gross",
}

PREDICTABLE_CODES = [c for c, a in ACCOUNTS.items() if not a.get("system")]


# --------------------------------------------------------------------------- prompt
def _coa_block() -> str:
    rows = []
    for c in PREDICTABLE_CODES:
        a = ACCOUNTS[c]
        rows.append(f"{c} {a['name']} [{a['type']}; bank {'/'.join(a['dirs'])}]")
    return "\n".join(rows)


SYSTEM_PROMPT = f"""You are a bookkeeping classifier for UAE small businesses.
Given ONE bank statement line (negative amount = money out, positive = money in), return ONLY a JSON object:
{{"account": "<code>", "vat": "<{'|'.join(VAT_CODES)}>", "counterparty": "<clean name, empty if unknown>", "needs_review": <true|false>}}
Never calculate amounts. If the line cannot be classified with confidence, use account 9999, vat OOS, needs_review true.

Chart of accounts (code name [type; allowed bank direction]):
{_coa_block()}

VAT codes:
""" + "\n".join(f"{k}: {v}" for k, v in VAT_CODES.items())


def user_prompt(txn: dict) -> str:
    return json.dumps(
        {"date": txn["date"], "description": txn["description"], "amount": txn["amount"], "currency": txn.get("currency", "AED")},
        ensure_ascii=False,
    )


def build_messages(txn: dict, label: dict | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(txn)}]
    if label is not None:
        msgs.append({"role": "assistant", "content": json.dumps(label, ensure_ascii=False)})
    return msgs


# JSON schema for guided decoding (vLLM / OpenAI response_format)
CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "account": {"type": "string", "enum": PREDICTABLE_CODES},
        "vat": {"type": "string", "enum": list(VAT_CODES)},
        "counterparty": {"type": "string"},
        "needs_review": {"type": "boolean"},
    },
    "required": ["account", "vat", "counterparty", "needs_review"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- parse + validate
def parse_output(text: str) -> tuple[dict | None, str | None]:
    """Extract the first JSON object from model output."""
    if text is None:
        return None, "empty output"
    t = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None, "no JSON object found"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return None, "JSON is not an object"
    return obj, None


def direction(txn: dict) -> str:
    return "in" if Decimal(str(txn["amount"])) > 0 else "out"


def validate_classification(c: dict, txn: dict) -> list[str]:
    """Business-rule checks on a model classification. Empty list = valid."""
    errs = []
    for k in ("account", "vat", "counterparty", "needs_review"):
        if k not in c:
            errs.append(f"missing field '{k}'")
    if errs:
        return errs
    acc = ACCOUNTS.get(str(c["account"]))
    if acc is None:
        errs.append(f"unknown account {c['account']}")
    elif acc.get("system"):
        errs.append(f"system account {c['account']} cannot be predicted")
    elif direction(txn) not in acc["dirs"]:
        errs.append(f"account {c['account']} not allowed for money {direction(txn)}")
    if c["vat"] not in VAT_CODES:
        errs.append(f"unknown VAT code {c['vat']}")
    if not isinstance(c["needs_review"], bool):
        errs.append("needs_review must be boolean")
    if str(c["account"]) == SUSPENSE and c.get("needs_review") is not True:
        errs.append("suspense account requires needs_review=true")
    if acc and acc["type"] == "income" and direction(txn) == "in" and c["vat"] == "NR":
        errs.append("NR is not valid on income")
    return errs


# --------------------------------------------------------------------------- posting engine
def _d(x) -> Decimal:
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


def post_entry(txn: dict, c: dict) -> dict:
    """Build a balanced double-entry journal entry. All arithmetic happens here."""
    amt = abs(_d(txn["amount"]))
    acct = str(c["account"])
    acc_type = ACCOUNTS[acct]["type"]
    split = c["vat"] == "SR"
    net = (amt / (1 + VAT_RATE)).quantize(CENT, rounding=ROUND_HALF_UP) if split else amt
    vat = amt - net
    # VAT on income -> output VAT payable; on costs/assets -> input VAT recoverable
    vat_acct = VAT_OUT if acc_type == "income" else VAT_IN

    lines = []
    if direction(txn) == "out":
        lines.append({"account": acct, "debit": net, "credit": Decimal(0)})
        if vat:
            lines.append({"account": vat_acct, "debit": vat, "credit": Decimal(0)})
        lines.append({"account": BANK, "debit": Decimal(0), "credit": amt})
    else:
        lines.append({"account": BANK, "debit": amt, "credit": Decimal(0)})
        lines.append({"account": acct, "debit": Decimal(0), "credit": net})
        if vat:
            lines.append({"account": vat_acct, "debit": Decimal(0), "credit": vat})

    dr = sum(l["debit"] for l in lines)
    cr = sum(l["credit"] for l in lines)
    if dr != cr:  # should be impossible by construction; hard stop if not
        raise ValueError(f"unbalanced entry {dr} != {cr}")
    return {
        "date": txn["date"],
        "memo": txn["description"],
        "counterparty": c.get("counterparty", ""),
        "status": "review" if c.get("needs_review") else "posted",
        "lines": [
            {"account": l["account"], "name": ACCOUNTS[l["account"]]["name"], "debit": float(l["debit"]), "credit": float(l["credit"])}
            for l in lines
        ],
    }


def classify_to_entry(raw_text: str, txn: dict) -> dict:
    """Full production path: model text -> parsed -> validated -> posted (or forced to review)."""
    c, err = parse_output(raw_text)
    errs = [err] if err else validate_classification(c, txn)
    if errs:
        # Never trust a broken prediction: route to suspense for a human.
        c = {"account": SUSPENSE, "vat": "OOS", "counterparty": "", "needs_review": True}
    entry = post_entry(txn, c)
    entry["model_errors"] = errs
    return entry


# --------------------------------------------------------------------------- scoring
def score_example(pred_text: str, txn: dict, label: dict) -> dict:
    c, err = parse_output(pred_text)
    row = {"json_valid": c is not None, "rule_valid": False, "balanced": False,
           "account": False, "vat": False, "review": False, "exact": False, "auto_posted": False, "error": err}
    if c is None:
        return row
    errs = validate_classification(c, txn)
    row["rule_valid"] = not errs
    if errs:
        row["error"] = "; ".join(errs)
        return row
    try:
        post_entry(txn, c)
        row["balanced"] = True
    except Exception as e:  # noqa: BLE001
        row["error"] = str(e)
    row["account"] = str(c["account"]) == label["account"]
    row["vat"] = c["vat"] == label["vat"]
    row["review"] = c["needs_review"] == label["needs_review"]
    row["exact"] = row["account"] and row["vat"] and row["review"]
    row["auto_posted"] = not c["needs_review"]
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    pct = lambda k: round(100 * sum(r[k] for r in rows) / n, 1)  # noqa: E731
    auto = [r for r in rows if r["auto_posted"]]
    return {
        "n": len(rows),
        "json_valid_%": pct("json_valid"),
        "rule_valid_%": pct("rule_valid"),
        "balanced_%": pct("balanced"),
        "account_acc_%": pct("account"),
        "vat_acc_%": pct("vat"),
        "review_flag_acc_%": pct("review"),
        "exact_match_%": pct("exact"),
        "auto_post_rate_%": round(100 * len(auto) / n, 1),
        # The production KPI: of what the model auto-posts, how much is fully right?
        "auto_post_precision_%": round(100 * sum(r["exact"] for r in auto) / (len(auto) or 1), 1),
    }
