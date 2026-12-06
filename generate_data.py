"""
generate_data.py — synthetic UAE SME bank-statement lines with programmatic (always-correct) labels.

Labels come from rules, not from an LLM, so they're free, instant and correct by construction.
Every example is still run through the validator + posting engine; failures are dropped.
Some vendors are HELD OUT of training and only appear in test -> measures generalization.

Usage:  python generate_data.py --train 3000 --test 300 --seed 42
Outputs: data/train.jsonl (chat format for SFT), data/test.jsonl (txn + label), data/stats.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from ledger_core import build_messages, post_entry, validate_classification

CITIES = ["DUBAI", "DXB", "ABU DHABI", "AUH", "SHARJAH", "SHJ", "AJMAN", "RAS AL KHAIMAH", "AL AIN"]
COUNTRIES = ["IRL", "USA", "SGP", "GBR", "NLD"]
PEOPLE = ["AHMED KHAN", "MOHAMMED ALI", "JOHN SMITH", "PRIYA NAIR", "FATIMA HASSAN", "JEAN NDAYISHIMIYE", "OMAR SAEED", "LI WEI"]
CUSTOMERS = ["BLUE OCEAN TECH LLC", "DESERT ROSE TRADING", "AL NOOR GENERAL TRADING", "SKYLINE EVENTS FZ LLC",
             "GREENLEAF RESTAURANTS LLC", "NOVA LOGISTICS FZE", "MARINA PROPERTIES LLC", "ATLAS CONSULTING DMCC"]
SUPPLIERS = ["AL MAYA TRADING LLC", "GULF PACKAGING FZE", "EMIRATES PRINTING PRESS", "STAR FOODSTUFF TRADING",
             "FAST TRACK LOGISTICS LLC", "BRIGHT IT SOLUTIONS", "HORIZON BUILDING MATERIALS", "PRIME OFFICE FURNITURE"]
OWNER = "ABDOUL SALAM"

# Vendors whose clean name is in HOLDOUT never appear in training data.
HOLDOUT = {"Emarat", "noon", "SEWA", "Tabby", "Virgin Mobile", "Five Guys", "Notion", "Al Futtaim Insurance",
           "NOVA LOGISTICS FZE", "STAR FOODSTUFF TRADING"}

T = {
    "pos": ["POS {d} {raw} {city} AE {card}", "PURCHASE {raw} {city} {card}", "{raw} {city} ARE",
            "APPLE PAY {raw} {city}", "CARD TXN {raw}*{ref}", "DEBIT CARD {card} {raw} {city}"],
    "online": ["{raw}*{ref} {country}", "INTERNET PURCHASE {raw} {card}", "{raw} {ref} {country}", "CARD {card} {raw}"],
    "dd": ["DD {raw} {ref}", "DIRECT DEBIT {raw} ACC {ref}", "{raw} BILL PAYMENT {ref}", "SMART PAY {raw} {ref}"],
    "trf_out": ["IBFT TO {raw} REF {ref}", "TRF TO {raw} INV {inv}", "OUTWARD TT {raw} {ref}", "FT {raw} {ref} PAYMENT"],
    "trf_in": ["IBFT FROM {raw} REF {ref}", "INWARD TRF {raw} INV-{inv}", "TT CREDIT {raw} {ref}", "FT FROM {raw}"],
}

# (weight, account|callable(amount)->account, vat, direction, style, vendors [(clean, [raw variants])], (min,max) amount)
SCENARIOS = [
    (8, "6110", "SR", "out", "pos", [("ENOC", ["ENOC", "ENOC 1043", "ENOC SVC STN"]), ("ADNOC", ["ADNOC", "ADNOC DIST", "ADNOC 772"]),
                                      ("Emarat", ["EMARAT", "EMARAT PETROL"]), ("EPPCO", ["EPPCO"])], (60, 450)),
    (5, "6120", "SR", "out", "dd", [("DEWA", ["DEWA", "DUBAI ELECTRICITY WATER"]), ("SEWA", ["SEWA", "SHARJAH ELEC WATER"]),
                                     ("ADDC", ["ADDC", "ABU DHABI DIST CO"]), ("Empower", ["EMPOWER", "EMPOWER COOLING"])], (300, 4500)),
    (5, "6130", "SR", "out", "dd", [("du", ["DU", "EITC DU", "DU TELECOM"]), ("e&", ["ETISALAT", "E& UAE", "ETISALAT BY E&"]),
                                     ("Virgin Mobile", ["VIRGIN MOBILE UAE"])], (150, 1800)),
    (4, "6100", "SR", "out", "trf_out", [("Landlord", ["EMAAR PROPERTIES RENT", "NAKHEEL RENT", "DUBAI PROPERTIES RENT", "RENT CHQ OFFICE"])], (4000, 45000)),
    (7, "6140", "SR", "out", "pos", [("Carrefour", ["CARREFOUR", "MAF CARREFOUR", "CARREFOUR MOE"]), ("Lulu", ["LULU HYPERMARKET", "LULU HYPER"]),
                                      ("Amazon", ["AMAZON.AE", "AMAZON AE MKTPL"]), ("noon", ["NOON.COM", "NOON E-COMMERCE"]), ("ACE", ["ACE HARDWARE"])], (25, 1200)),
    (4, lambda a: "1500" if a >= 2500 else "6140", "SR", "out", "pos",
     [("Sharaf DG", ["SHARAF DG", "SHARAF DG LLC"]), ("Jumbo", ["JUMBO ELECTRONICS"]), ("Apple", ["APPLE STORE DUBAI MALL", "APPLE.COM/AE"])], (150, 9500)),
    (6, "6150", "OOS", "out", "online", [("Google Workspace", ["GOOGLE *WORKSPACE", "GOOGLE GSUITE"]), ("Microsoft", ["MSFT *AZURE", "MICROSOFT 365"]),
                                          ("AWS", ["AWS EMEA", "AMAZON WEB SERVICES"]), ("Zoho", ["ZOHO CORP"]), ("OpenAI", ["OPENAI *CHATGPT", "OPENAI API"]),
                                          ("Canva", ["CANVA*", "CANVA PTY"]), ("Notion", ["NOTION LABS"])], (20, 2500)),
    (4, "6600", "OOS", "out", "online", [("Meta Ads", ["FACEBK *ADS", "META ADS", "FACEBK *X7Y2"]), ("Google Ads", ["GOOGLE *ADS", "GOOGLE ADWORDS"]),
                                          ("LinkedIn Ads", ["LINKEDIN *ADS"])], (100, 6000)),
    (5, "6160", "NR", "out", "pos", [("Starbucks", ["STARBUCKS", "STARBUCKS DIFC"]), ("Tim Hortons", ["TIM HORTONS"]), ("Shake Shack", ["SHAKE SHACK"]),
                                      ("Zuma", ["ZUMA DIFC"]), ("Salt", ["SALT KITE BEACH"]), ("Five Guys", ["FIVE GUYS"])], (18, 1400)),
    (3, "6170", "ZR", "out", "online", [("Emirates", ["EMIRATES AIRLINE", "EMIRATES.COM"]), ("flydubai", ["FLYDUBAI", "FLYDUBAI.COM"]),
                                         ("Air Arabia", ["AIR ARABIA"])], (450, 6500)),
    (2, "6170", "SR", "out", "pos", [("Rove Hotels", ["ROVE HOTELS"]), ("Jumeirah", ["JUMEIRAH HOTELS"])], (350, 3500)),
    (6, "6180", "SR", "out", "pos", [("Careem", ["CAREEM", "CAREEM RIDE"]), ("Uber", ["UBER *TRIP", "UBER BV"]), ("DTC", ["DTC TAXI"])], (12, 180)),
    (4, "6180", "OOS", "out", "dd", [("Salik", ["SALIK RECHARGE", "SALIK TOPUP"]), ("Parkin", ["PARKIN", "RTA PARKING"])], (20, 300)),
    (6, "6300", "OOS", "out", "custom", [("Payroll", ["WPS SALARY TRANSFER {mon}", "SALARY {mon} WPS BATCH {ref}", "PAYROLL WPS {ref}"])], (3000, 60000)),
    (4, "6400", "SR", "out", "custom", [("Bank", ["SERVICE CHARGE", "IBFT CHARGE {ref}", "MONTHLY ACCOUNT FEE", "TT CHARGES {ref}", "CHEQUE BOOK FEE"])], (5, 160)),
    (4, "6500", "OOS", "out", "dd", [("Dubai Economy", ["DUBAI ECONOMY DED", "DET LICENSE RENEWAL"]), ("GDRFA", ["GDRFA DUBAI", "GDRFA VISA"]),
                                      ("ICP", ["ICP SMART SERVICES"]), ("RAKEZ", ["RAKEZ LICENSE RENEWAL", "RAKEZ FZ"]), ("MOHRE", ["MOHRE TASHEEL"])], (200, 15000)),
    (2, "6510", "OOS", "out", "dd", [("RTA", ["RTA FINE", "DUBAI POLICE FINE", "RTA TRAFFIC FINE"])], (100, 3000)),
    (2, "6700", "SR", "out", "trf_out", [("Auditor", ["MKS CHARTERED ACCOUNTANTS", "AUDIT FEES ACCOUNTANTS LLC"]), ("Law firm", ["AL TAMIMI LEGAL"])], (1500, 25000)),
    (2, "6800", "SR", "out", "dd", [("AXA GIG", ["AXA GIG GULF"]), ("Orient Insurance", ["ORIENT INSURANCE"]), ("Al Futtaim Insurance", ["AL FUTTAIM INSURANCE"])], (300, 9000)),
    (8, "2010", "OOS", "out", "trf_out", [(s, [s]) for s in SUPPLIERS], (500, 80000)),
    (8, "1100", "OOS", "in", "trf_in", [(c, [c]) for c in CUSTOMERS], (500, 120000)),
    (5, "4000", "SR", "in", "custom", [("Network International", ["NETWORK INTL SETTLEMENT {ref}", "NI MERCH SETTL {ref}"]),
                                        ("Magnati", ["MAGNATI MERCH SETTL {ref}"]), ("Stripe", ["STRIPE PAYOUT {ref}"]),
                                        ("Tabby", ["TABBY SETTLEMENT {ref}"])], (200, 30000)),
    (1, "4100", "EX", "in", "custom", [("Bank", ["PROFIT CREDIT", "PROFIT PAID {mon}", "INTEREST CREDIT"])], (5, 900)),
    (2, "2500", "OOS", "out", "custom", [("Credit card", ["CC PAYMENT {card}", "CREDIT CARD PAYMENT {card}"])], (500, 25000)),
    (2, "2300", "OOS", "out", "custom", [("Loan", ["LOAN INSTALLMENT {ref}", "BUSINESS FINANCE EMI {ref}"])], (1500, 15000)),
    (2, "1000", "OOS", "out", "custom", [("Cash", ["ATM WDL {city}", "CASH WITHDRAWAL ATM {ref}"])], (100, 3000)),
    (1, "3000", "OOS", "in", "custom", [(OWNER, ["TRF FROM " + OWNER + " CAPITAL", "CASH DEP OWNER CAPITAL", "CAPITAL INJECTION " + OWNER])], (5000, 100000)),
    (1, "3100", "OOS", "out", "custom", [(OWNER, ["TRF TO " + OWNER + " PERSONAL", "OWNER DRAWINGS " + OWNER])], (1000, 20000)),
    (2, "6140", "SR", "in", "custom", [("Amazon", ["REFUND AMAZON.AE {ref}", "AMAZON AE REFUND"]), ("Carrefour", ["REFUND CARREFOUR {ref}"])], (20, 600)),
    # Genuinely ambiguous lines -> suspense + human review
    (6, "9999", "OOS", "both", "custom", [("", ["TRANSFER REF {ref}", "FT {ref}", "MISC DEBIT {ref}", "CHQ {ref}", "INWARD REMIT {person}",
                                                 "IBFT TO {person} REF {ref}", "IBFT FROM {person}", "CASH DEP {ref}", "ADJUSTMENT {ref}"])], (50, 20000)),
]


def rnd_ref(r, n=6):
    return "".join(r.choice("0123456789") for _ in range(n))


def fill(tpl, r, raw, d):
    return tpl.format(raw=raw, d=d.strftime("%d%m"), city=r.choice(CITIES), country=r.choice(COUNTRIES),
                      card="XXXX" + rnd_ref(r, 4), ref=rnd_ref(r, r.choice([5, 6, 8])), inv=rnd_ref(r, 4),
                      mon=d.strftime("%b").upper(), person=r.choice(PEOPLE))


def noisy(s, r):
    s = " ".join(s.split())
    x = r.random()
    if x < 0.08:
        s = s.lower()
    elif x < 0.14:
        s = s.title()
    if r.random() < 0.10 and len(s) > 30:
        s = s[: r.randint(24, 34)]  # bank truncation
    return s


def amount_for(lo, hi, r):
    a = r.uniform(lo, hi)
    return round(a, 2) if r.random() < 0.7 else float(round(a))  # mix of cents and round numbers


def make_example(r, start: date, want_holdout: bool | None):
    weights = [s[0] for s in SCENARIOS]
    while True:
        _, acct, vat, dirn, style, vendors, (lo, hi) = r.choices(SCENARIOS, weights=weights)[0]
        pool = [v for v in vendors if (want_holdout is None) or ((v[0] in HOLDOUT) == want_holdout)]
        if pool:
            break
    clean, raws = r.choice(pool)
    raw = r.choice(raws)
    d = start + timedelta(days=r.randint(0, 364))
    tpl = raw if style == "custom" else r.choice(T[style])
    desc = noisy(fill(tpl, r, raw, d), r)
    amt = amount_for(lo, hi, r)
    out = dirn == "out" or (dirn == "both" and r.random() < 0.55)
    account = acct(amt) if callable(acct) else acct
    txn = {"date": d.isoformat(), "description": desc, "amount": -amt if out else amt, "currency": "AED"}
    label = {"account": account, "vat": vat, "counterparty": clean, "needs_review": account == "9999"}
    return txn, label, clean in HOLDOUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--holdout-share", type=float, default=0.25, help="share of test from held-out vendors")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    r = random.Random(a.seed)
    start = date(2025, 1, 1)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    seen_desc, dropped = set(), 0

    def gen(n, holdout_flag):
        nonlocal dropped
        rows = []
        while len(rows) < n:
            txn, label, ho = make_example(r, start, holdout_flag)
            if txn["description"] in seen_desc:
                continue
            if validate_classification(label, txn):
                dropped += 1
                continue
            try:
                post_entry(txn, label)
            except ValueError:
                dropped += 1
                continue
            seen_desc.add(txn["description"])
            rows.append({"txn": txn, "label": label, "holdout": ho})
        return rows

    n_ho = int(a.test * a.holdout_share)
    test = gen(a.test - n_ho, False) + gen(n_ho, True)
    train = gen(a.train, False)
    r.shuffle(test)

    with open(out / "train.jsonl", "w") as f:
        for ex in train:
            f.write(json.dumps({"messages": build_messages(ex["txn"], ex["label"])}, ensure_ascii=False) + "\n")
    with open(out / "test.jsonl", "w") as f:
        for i, ex in enumerate(test):
            f.write(json.dumps({"id": i, **ex}, ensure_ascii=False) + "\n")

    stats = {"train": len(train), "test": len(test), "test_holdout": n_ho, "dropped_invalid": dropped,
             "train_accounts": Counter(e["label"]["account"] for e in train).most_common(),
             "train_review_%": round(100 * sum(e["label"]["needs_review"] for e in train) / len(train), 1)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "train_accounts"}, indent=2))
    print("examples:")
    for ex in test[:6]:
        print(" ", ex["txn"]["amount"], "|", ex["txn"]["description"], "->", ex["label"])


if __name__ == "__main__":
    main()
