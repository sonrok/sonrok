#!/usr/bin/env python3
"""
Synthetic account-to-account (A2A) payment datasets for testing Trident.

Produces three ~10,000-row datasets that describe the same kind of business
event (a credit transfer from one bank account to another) but come from
three differently configured "source systems":

  ds1  Rheinwald Bank AG (DE)    - SEPA credit transfers, ISO 20022 / German
                                   column names, ';' separator, decimal comma
  ds2  Thamesgate Bank plc (UK)  - Faster Payments / BACS / CHAPS, snake_case
                                   columns, sort code + account number
  ds3  Meridian Trust Bank (US)  - wires / ACH / RTP / SWIFT cross-border,
                                   "Title Case" core-banking export columns

Every dataset gets realistic noise and missingness. Ground truth is written
alongside so that Trident's auto-mapping and data-quality findings can be
scored:

  ground_truth/<ds>_column_mapping.json   source column -> canonical field
  ground_truth/<ds>_clean.csv             noise-free records, canonical names
  ground_truth/<ds>_noise_log.csv         every injected issue (row, column)

Only numpy + pandas are required. The output is deterministic (fixed seed).
All names, banks, BICs and account numbers are fictitious.
"""
from __future__ import annotations

import json
import string
import uuid
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261216
N_ROWS = 10_000
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GT_DIR = ROOT / "ground_truth"

# --------------------------------------------------------------------------
# Canonical schema (the target Trident should map onto)
# --------------------------------------------------------------------------
CANONICAL = {
    "transaction_id": "Unique identifier of the transaction in the source system",
    "end_to_end_id": "End-to-end reference passed along the payment chain (ISO 20022 EndToEndId / UETR)",
    "message_id": "Identifier of the message / file / batch that carried the payment",
    "created_at": "Timestamp the payment was initiated / entered",
    "booking_date": "Date the payment was booked / posted to the account",
    "value_date": "Settlement / value date",
    "direction": "Debit (outgoing) or credit (incoming) from the bank customer's perspective",
    "amount": "Payment amount in transaction currency",
    "currency": "ISO 4217 transaction currency",
    "fx_rate": "Exchange rate transaction currency -> base currency",
    "amount_base_ccy": "Amount converted to the bank's base currency",
    "fee_amount": "Fee charged for the payment",
    "debtor_name": "Name of the payer / ordering customer",
    "debtor_account": "Payer account (IBAN or local account number)",
    "debtor_bank_bic": "BIC of the payer's bank",
    "debtor_bank_code": "National clearing code of the payer's bank (sort code, ABA routing)",
    "debtor_country": "Country of the payer",
    "creditor_name": "Name of the payee / beneficiary",
    "creditor_account": "Payee account (IBAN or local account number)",
    "creditor_bank_bic": "BIC of the payee's bank",
    "creditor_bank_code": "National clearing code of the payee's bank (sort code, ABA routing)",
    "creditor_country": "Country of the payee",
    "payment_scheme": "Payment rail / scheme (SEPA SCT, SCT Inst, FPS, BACS, CHAPS, SWIFT, ACH, ...)",
    "channel": "Channel through which the payment was initiated",
    "remittance_info": "Unstructured remittance information / payment reference",
    "purpose_code": "ISO 20022 purpose code",
    "charge_bearer": "Who bears the charges (SLEV, SHA, OUR, BEN)",
    "status": "Processing status of the payment",
    "status_reason": "Reject / return reason",
    "customer_id": "Bank-internal customer identifier (CIF)",
    "balance_after": "Account balance after the payment was booked",
    "confirmation_of_payee": "Result of the payee name check (UK Confirmation of Payee)",
}

# --------------------------------------------------------------------------
# Reference data (all fictitious)
# --------------------------------------------------------------------------
EN_FIRST = ["James", "Oliver", "Emily", "Sophie", "Thomas", "Charlotte", "Daniel", "Amelia", "Harry",
            "Grace", "Jack", "Olivia", "William", "Chloe", "George", "Lucy", "Michael", "Sarah",
            "David", "Emma", "Liam", "Aoife", "Ciarán", "Siobhán", "Priya", "Mohammed", "Fatima"]
EN_LAST = ["Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Johnson", "Davies", "Patel",
           "Evans", "Thomas", "Roberts", "Walker", "Wright", "Robinson", "Thompson", "O'Brien",
           "Murphy", "Kelly", "McCarthy", "Khan", "Hughes", "Edwards", "Green", "Hall", "Clarke"]
NAMES = {
    "DE": (["Jürgen", "Lukas", "Anna", "Sophie", "Maximilian", "Lena", "Felix", "Hannah", "Jonas",
            "Marie", "Björn", "Katharina", "Stefan", "Sabine", "Matthias", "Ute", "Uwe", "Jörg"],
           ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker",
            "Schulz", "Hoffmann", "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf",
            "Schröder", "Neumann", "Schwarz", "Zimmermann", "Krüger", "Hartmann", "Lange", "Weiß"]),
    "AT": (["Lukas", "Anna", "Florian", "Lena", "Tobias", "Julia", "Michael", "Theresa"],
           ["Gruber", "Huber", "Bauer", "Wagner", "Pichler", "Steiner", "Moser", "Mayer", "Hofer"]),
    "FR": (["François", "Hélène", "Julien", "Camille", "Mathieu", "Chloé", "Antoine", "Léa",
            "Nicolas", "Margaux", "Benoît", "Élodie"],
           ["Martin", "Bernard", "Dubois", "Thomas", "Robert", "Richard", "Petit", "Durand",
            "Leroy", "Moreau", "Lefèvre", "Girard", "Fournier", "Lambert"]),
    "NL": (["Daan", "Sem", "Emma", "Julia", "Bram", "Sanne", "Lars", "Fleur", "Thijs"],
           ["de Jong", "Jansen", "de Vries", "van den Berg", "van Dijk", "Bakker", "Janssen",
            "Visser", "Smit", "Meijer", "de Boer"]),
    "BE": (["Lucas", "Louise", "Arthur", "Elise", "Noah", "Marie", "Wout", "Lotte"],
           ["Peeters", "Janssens", "Maes", "Jacobs", "Mertens", "Willems", "Claes", "Dubois"]),
    "ES": (["José", "María", "Javier", "Lucía", "Alejandro", "Carmen", "Sergio", "Paula", "Íñigo"],
           ["García", "Fernández", "González", "Rodríguez", "López", "Martínez", "Sánchez",
            "Pérez", "Gómez", "Muñoz", "Jiménez"]),
    "IT": (["Giuseppe", "Giulia", "Marco", "Francesca", "Luca", "Chiara", "Matteo", "Sara"],
           ["Rossi", "Russo", "Ferrari", "Esposito", "Bianchi", "Romano", "Colombo", "Ricci",
            "Marino", "Greco"]),
    "PT": (["João", "Inês", "Tiago", "Beatriz", "Gonçalo", "Mariana"],
           ["Silva", "Santos", "Ferreira", "Pereira", "Oliveira", "Costa", "Gonçalves"]),
    "PL": (["Łukasz", "Agnieszka", "Piotr", "Katarzyna", "Paweł", "Małgorzata", "Tomasz"],
           ["Nowak", "Kowalski", "Wiśniewski", "Wójcik", "Kowalczyk", "Kamiński", "Lewandowski"]),
    "SE": (["Erik", "Anna", "Lars", "Maja", "Johan", "Elsa", "Björn"],
           ["Andersson", "Johansson", "Karlsson", "Nilsson", "Eriksson", "Larsson", "Öberg"]),
    "CH": (["Luca", "Lara", "Noah", "Mia", "Jan", "Laura"],
           ["Müller", "Meier", "Schmid", "Keller", "Weber", "Huber", "Brunner"]),
    "IN": (["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Arjun", "Kavya"],
           ["Sharma", "Patel", "Gupta", "Reddy", "Iyer", "Nair", "Singh", "Mehta"]),
    "CN": (["Wei", "Fang", "Jing", "Lei", "Min", "Hao", "Xiu Ying"],
           ["Wang", "Li", "Zhang", "Liu", "Chen", "Yang", "Huang", "Zhao"]),
    "JP": (["Haruto", "Yui", "Sota", "Hina", "Ren", "Aoi"],
           ["Sato", "Suzuki", "Takahashi", "Tanaka", "Watanabe", "Ito", "Yamamoto"]),
    "MX": (["Santiago", "Valentina", "Mateo", "Regina", "Diego", "Ximena"],
           ["Hernández", "García", "Martínez", "López", "González", "Ramírez", "Flores"]),
    "AE": (["Ahmed", "Fatima", "Omar", "Mariam", "Khalid", "Aisha"],
           ["Al Mansoori", "Al Hashimi", "Al Nuaimi", "Al Suwaidi", "Al Mazrouei"]),
}
NAMES["LU"] = NAMES["FR"]
for _cc in ("GB", "IE", "US", "CA", "AU"):
    NAMES[_cc] = (EN_FIRST, EN_LAST)
for _cc in ("SG", "HK"):
    NAMES[_cc] = (NAMES["CN"][0] + ["Daniel", "Grace", "Marcus", "Rachel"], NAMES["CN"][1] + ["Tan", "Lim", "Ng", "Wong"])

CO_A = ["Nordic", "Alpine", "Bluewater", "Harbor", "Summit", "Vertex", "Atlas", "Granite", "Silverline",
        "Oakridge", "Maple", "Brightway", "Delta", "Pioneer", "Crescent", "Evergreen", "Horizon",
        "Keystone", "Lumen", "Orion", "Redwood", "Northgate", "Sunrise", "Polaris", "Cobalt", "Riverside"]
CO_B = ["Logistics", "Consulting", "Foods", "Systems", "Trading", "Energy", "Media", "Builders",
        "Pharma", "Textiles", "Motors", "Software", "Partners", "Supplies", "Holdings", "Retail",
        "Analytics", "Design", "Farms", "Clinic", "Properties", "Utilities", "Telecom", "Insurance"]
CO_SUFFIX = {"DE": ["GmbH", "AG", "GmbH & Co. KG", "e.K."], "AT": ["GmbH", "AG"], "CH": ["AG", "GmbH", "SA"],
             "FR": ["SARL", "SAS", "SA"], "BE": ["BV", "SRL", "NV"], "NL": ["B.V.", "N.V."],
             "ES": ["S.L.", "S.A."], "IT": ["S.r.l.", "S.p.A."], "PT": ["Lda", "S.A."],
             "PL": ["Sp. z o.o.", "S.A."], "LU": ["S.A.", "S.à r.l."], "SE": ["AB"], "GB": ["Ltd", "plc", "LLP", "Limited"],
             "IE": ["Ltd", "DAC"], "US": ["Inc.", "LLC", "Corp."], "CA": ["Inc.", "Ltd."],
             "AU": ["Pty Ltd"], "IN": ["Pvt Ltd", "Ltd"], "CN": ["Co., Ltd."], "HK": ["Limited"],
             "SG": ["Pte Ltd"], "JP": ["K.K.", "Co., Ltd."], "MX": ["S.A. de C.V."], "AE": ["LLC", "FZE"]}

# IBAN BBAN layout: (bank-identifier segments, account segments); n = digit, a = upper letter
IBAN_SPEC = {
    "DE": ([("n", 8)], [("n", 10)]), "AT": ([("n", 5)], [("n", 11)]), "CH": ([("n", 5)], [("n", 12)]),
    "FR": ([("n", 5), ("n", 5)], [("n", 11), ("n", 2)]), "BE": ([("n", 3)], [("n", 9)]),
    "NL": ([("a", 4)], [("n", 10)]), "ES": ([("n", 4), ("n", 4)], [("n", 2), ("n", 10)]),
    "IT": ([("a", 1), ("n", 5), ("n", 5)], [("n", 12)]), "PT": ([("n", 4), ("n", 4)], [("n", 13)]),
    "PL": ([("n", 8)], [("n", 16)]), "SE": ([("n", 3)], [("n", 17)]), "IE": ([("a", 4), ("n", 6)], [("n", 8)]),
    "GB": ([("a", 4), ("n", 6)], [("n", 8)]), "AE": ([("n", 3)], [("n", 16)]), "LU": ([("n", 3)], [("n", 13)]),
}
LOCAL_ACCT_LEN = {"US": (8, 12), "CA": (7, 12), "AU": (6, 9), "IN": (11, 16), "CN": (16, 19),
                  "HK": (9, 12), "SG": (9, 11), "JP": (7, 7), "MX": (18, 18)}
CCY_OF = {"DE": "EUR", "AT": "EUR", "FR": "EUR", "BE": "EUR", "NL": "EUR", "ES": "EUR", "IT": "EUR",
          "PT": "EUR", "IE": "EUR", "LU": "EUR", "GB": "GBP", "CH": "CHF", "PL": "PLN", "SE": "SEK",
          "US": "USD", "CA": "CAD", "AU": "AUD", "IN": "INR", "CN": "CNY", "HK": "HKD", "SG": "SGD",
          "JP": "JPY", "MX": "MXN", "AE": "AED"}
USD_PER_UNIT = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "CHF": 1.13, "CAD": 0.73, "AUD": 0.66,
                "JPY": 0.0067, "INR": 0.012, "SGD": 0.74, "HKD": 0.128, "MXN": 0.055, "CNY": 0.138,
                "AED": 0.2723, "PLN": 0.25, "SEK": 0.095}
ISO3 = {"DE": "DEU", "AT": "AUT", "FR": "FRA", "BE": "BEL", "NL": "NLD", "ES": "ESP", "IT": "ITA",
        "PT": "PRT", "IE": "IRL", "LU": "LUX", "GB": "GBR", "CH": "CHE", "PL": "POL", "SE": "SWE",
        "US": "USA", "CA": "CAN", "AU": "AUS", "IN": "IND", "CN": "CHN", "HK": "HKG", "SG": "SGP",
        "JP": "JPN", "MX": "MEX", "AE": "ARE"}
CNAME = {"DE": "Germany", "AT": "Austria", "FR": "France", "BE": "Belgium", "NL": "Netherlands",
         "ES": "Spain", "IT": "Italy", "PT": "Portugal", "IE": "Ireland", "LU": "Luxembourg",
         "GB": "United Kingdom", "CH": "Switzerland", "PL": "Poland", "SE": "Sweden",
         "US": "United States", "CA": "Canada", "AU": "Australia", "IN": "India", "CN": "China",
         "HK": "Hong Kong", "SG": "Singapore", "JP": "Japan", "MX": "Mexico", "AE": "United Arab Emirates"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]

REJECT_REASONS = {  # ISO 20022 ExternalStatusReason codes -> text
    "AC01": "Incorrect account number", "AC04": "Closed account number", "AC06": "Blocked account",
    "AM04": "Insufficient funds", "AM05": "Duplication", "BE04": "Missing creditor address",
    "FF01": "Invalid file format", "MS03": "Not specified reason agent generated",
    "RR04": "Regulatory reason", "AG01": "Transaction forbidden", "CUST": "Requested by customer",
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
class Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def choice(self, seq, p=None):
        return seq[self.rng.choice(len(seq), p=p)]

    def digits(self, n: int) -> str:
        return "".join(self.rng.choice(list(string.digits), n))

    def letters(self, n: int) -> str:
        return "".join(self.rng.choice(list(string.ascii_uppercase), n))

    def seg(self, spec) -> str:
        return "".join(self.digits(k) if t == "n" else self.letters(k) for t, k in spec)

    def u(self) -> float:
        return float(self.rng.random())


def iban_check(cc: str, bban: str) -> str:
    rearranged = bban + cc + "00"
    num = "".join(str(int(ch, 36)) for ch in rearranged)
    return f"{98 - int(num) % 97:02d}"


def make_iban(cc: str, bban: str) -> str:
    return f"{cc}{iban_check(cc, bban)}{bban}"


def aba_routing(g: Gen) -> str:
    d = [int(x) for x in g.digits(8)]
    s = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])
    return "".join(map(str, d)) + str((10 - s % 10) % 10)


class Bank:
    def __init__(self, g: Gen, cc: str, bic4: str | None = None):
        self.cc = cc
        self.bic = (bic4 or g.letters(4)) + cc + g.choice(["2", "F", "M", "X", "B", "P"]) + g.choice(list("XLMN0123"))
        if g.u() < 0.3:
            self.bic += g.letters(3)
        self.code_spec = IBAN_SPEC.get(cc)
        self.nat_code = g.seg(self.code_spec[0]) if self.code_spec else None
        if cc in ("GB", "IE"):   # first segment = 4 letters tied to the BIC
            self.nat_code = self.bic[:4]
            self.sort_prefix = g.digits(2)
        if cc == "US":
            self.routing = aba_routing(g)


def make_account(g: Gen, bank: Bank) -> dict:
    cc = bank.cc
    acct = {"bic": bank.bic, "country": cc, "iban": None, "account": None, "bank_code": None}
    if cc in ("GB", "IE"):
        sort = bank.sort_prefix + g.digits(4)
        num = g.digits(8)
        acct.update(iban=make_iban(cc, bank.nat_code + sort + num), account=num, bank_code=sort)
    elif cc in IBAN_SPEC:
        acct.update(iban=make_iban(cc, bank.nat_code + g.seg(IBAN_SPEC[cc][1])))
        acct["account"] = acct["iban"]
    else:
        lo, hi = LOCAL_ACCT_LEN[cc]
        acct["account"] = g.digits(int(g.rng.integers(lo, hi + 1)))
        if cc == "US":
            acct["bank_code"] = bank.routing
    return acct


def person_name(g: Gen, cc: str) -> str:
    first, last = NAMES[cc]
    name = f"{g.choice(first)} {g.choice(last)}"
    if g.u() < 0.08:
        name = f"{g.choice(first)} {name}"           # middle name
    return name


def company_name(g: Gen, cc: str) -> str:
    return f"{g.choice(CO_A)} {g.choice(CO_B)} {g.choice(CO_SUFFIX[cc])}"


def make_party(g: Gen, cc: str, banks: dict, kind: str) -> dict:
    bank = g.choice(banks[cc])
    p = make_account(g, bank)
    p["kind"] = kind
    p["name"] = person_name(g, cc) if kind == "P" else company_name(g, cc)
    return p


def zipf_weights(n: int, a: float = 1.1) -> np.ndarray:
    w = 1.0 / np.arange(1, n + 1) ** a
    return w / w.sum()


def sample_ts(g: Gen, category: str, year: int = 2025) -> pd.Timestamp:
    if category == "SALA":
        month = int(g.rng.integers(1, 13))
        day = int(g.rng.integers(24, 29))
    elif category == "RENT" and g.u() < 0.7:
        month = int(g.rng.integers(1, 13))
        day = int(g.rng.integers(1, 4))
    else:
        doy = int(g.rng.integers(0, 365))
        d = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=doy)
        while d.weekday() >= 5 and g.u() < 0.6:      # thinner weekends
            d = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=int(g.rng.integers(0, 365)))
        month, day = d.month, d.day
    hours = np.array([.2, .1, .1, .1, .1, .3, .8, 2, 4, 6, 7, 7, 6, 6, 6, 6, 5, 4, 4, 4, 3, 2, 1, .5])
    hour = int(g.rng.choice(24, p=hours / hours.sum()))
    return pd.Timestamp(year, month, day, hour, int(g.rng.integers(0, 60)), int(g.rng.integers(0, 60)),
                        int(g.rng.integers(0, 1000)) * 1000)


def busday(d: pd.Timestamp, n: int) -> pd.Timestamp:
    return pd.Timestamp(np.busday_offset(d.date(), n, roll="forward"))


def amount_for(g: Gen, category: str, kind: str) -> float:
    r = g.rng
    if category == "SALA":
        return round(float(r.normal(3200, 900)), 2) if g.u() < 0.6 else float(round(r.normal(3200, 900), -1))
    if category == "RENT":
        return float(round(r.lognormal(np.log(1100 if kind == "P" else 4500), 0.35) / 50) * 50)
    if category == "SAVG":
        return float(round(r.lognormal(np.log(300), 0.9), -1))
    if category == "P2P":
        return round(float(r.lognormal(np.log(45), 0.9)), 2 if g.u() < 0.5 else 0)
    if category == "TAXS":
        return round(float(r.lognormal(np.log(900 if kind == "P" else 12000), 1.0)), 2)
    if category in ("SUPP", "GDDS", "INTC"):
        return round(float(r.lognormal(np.log(250 if kind == "P" else 4800), 1.3)), 2)
    return round(float(r.lognormal(np.log(120), 0.8)), 2)       # ELEC, LOAR, CHAR, OTHR


def remittance(g: Gen, category: str, ts: pd.Timestamp, creditor: str) -> str:
    m = MONTHS[ts.month - 1]
    yr = ts.year
    templates = {
        "SALA": [f"Salary {m} {yr}", f"SALARY {ts.month:02d}/{yr}", f"Payroll {m[:3]} {yr}", f"Gehalt {m} {yr}"],
        "RENT": [f"Rent {m}", f"Rent {m} {yr} flat {g.rng.integers(1, 40)}", f"Miete {m}", f"RENT {ts.month:02d}{yr}"],
        "SAVG": ["Savings", "Transfer to savings", "Own account transfer", "Rainy day fund"],
        "P2P": ["Dinner", "Thanks!", "Birthday gift", "Concert tickets", "Holiday share", "For the taxi",
                "Football", "Pizza night", "Your half", "Loan payback", "Wedding gift", ":)", "Groceries"],
        "TAXS": [f"Tax ref {g.digits(10)}", f"VAT Q{(ts.month - 1) // 3 + 1} {yr}", f"Income tax {yr - 1}"],
        "SUPP": [f"Invoice INV-{yr}-{g.digits(5)}", f"INV {g.digits(6)}", f"Inv. no. {g.letters(2)}{g.digits(6)}",
                 f"Payment of invoice {g.digits(7)} dd {ts.day:02d}.{ts.month:02d}.{yr}", f"PO {g.digits(8)}"],
        "GDDS": [f"Order {g.digits(9)}", f"Purchase order PO-{g.digits(6)}"],
        "INTC": ["Intercompany settlement", f"IC funding {m}", "Cash pooling"],
        "ELEC": [f"Customer no {g.digits(8)} electricity", f"Energy bill {m}", f"Acct {g.digits(9)} utilities"],
        "LOAR": [f"Loan {g.digits(10)} instalment", f"Repayment {m}", f"Credit agreement {g.digits(8)}"],
        "CHAR": ["Donation", "Monthly donation", "Spende", "Charity gift"],
        "OTHR": ["Payment", "Transfer", "Ref " + g.digits(6), ""],
    }
    return g.choice(templates[category])


PURPOSE_BY_CAT = {"SALA": "SALA", "RENT": "RENT", "SAVG": "SAVG", "P2P": "OTHR", "TAXS": "TAXS",
                  "SUPP": "SUPP", "GDDS": "GDDS", "INTC": "INTC", "ELEC": "ELEC", "LOAR": "LOAR",
                  "CHAR": "CHAR", "OTHR": "OTHR"}
CATS_P = (["P2P", "RENT", "ELEC", "LOAR", "SAVG", "SUPP", "CHAR", "TAXS", "OTHR"],
          [.34, .12, .12, .07, .10, .12, .04, .03, .06])
CATS_B = (["SUPP", "SALA", "TAXS", "RENT", "LOAR", "INTC", "GDDS", "ELEC", "OTHR"],
          [.42, .22, .06, .05, .04, .06, .07, .05, .03])


def pick_status(g: Gen, extra: dict | None = None) -> tuple[str, str | None]:
    statuses = {"SETTLED": .925, "PENDING": .02, "REJECTED": .03, "RETURNED": .015, "CANCELLED": .01}
    if extra:
        statuses.update(extra)
    keys = list(statuses)
    p = np.array(list(statuses.values()))
    st = g.choice(keys, p=p / p.sum())
    reason = None
    if st == "REJECTED":
        reason = g.choice(["AC01", "AC04", "AC06", "AM04", "AM05", "FF01", "MS03", "RR04", "AG01"],
                          p=[.18, .12, .06, .30, .05, .04, .10, .07, .08])
    elif st == "RETURNED":
        reason = g.choice(["AC01", "AC04", "BE04", "MS03"], p=[.4, .35, .1, .15])
    elif st == "CANCELLED":
        reason = "CUST"
    return st, reason


# --------------------------------------------------------------------------
# Noise engine
# --------------------------------------------------------------------------
class Noise:
    """Applies noise to a frame of strings and logs every change by row id."""

    NA_TOKENS = {"", "N/A", "NULL", "null", "n/a", "-", "NONE", "?"}

    def __init__(self, g: Gen, df: pd.DataFrame):
        self.g = g
        self.df = df
        self.log: list[dict] = []

    def _rows(self, col, rate, mask=None):
        s = self.df[col]
        ok = s.notna() & ~s.astype(str).isin(self.NA_TOKENS)
        if mask is not None:
            ok &= mask
        idx = self.df.index[ok.values]
        k = self.g.rng.binomial(len(idx), rate)
        return self.g.rng.choice(idx, size=k, replace=False) if k else []

    def apply(self, col, rate, fn, issue, mask=None):
        for i in self._rows(col, rate, mask):
            old = self.df.at[i, col]
            new = fn(old)
            if new != old:
                self.df.at[i, col] = new
                self.log.append({"_rid": self.df.at[i, "_rid"], "canonical_field": col, "issue": issue,
                                 "original_value": old, "noisy_value": new})

    def missing(self, col, rate, tokens=("",), mask=None, issue="missing_value"):
        self.apply(col, rate, lambda v: self.g.choice(list(tokens)), issue, mask)

    def whitespace(self, col, rate):
        self.apply(col, rate, lambda v: self.g.choice([" ", "  ", "\t"]) + v if self.g.u() < .4
                   else v + self.g.choice([" ", "   "]), "leading_trailing_whitespace")

    def case(self, col, rate):
        self.apply(col, rate, lambda v: v.upper() if self.g.u() < .6 else v.lower(), "inconsistent_case")

    def mojibake(self, col, rate):
        nonascii = self.df[col].astype(str).map(lambda s: not s.isascii())
        self.apply(col, rate, lambda v: v.encode("utf-8").decode("latin-1"), "encoding_mojibake", nonascii)

    def typo(self, col, rate):
        def f(v):
            if len(v) < 4:
                return v
            i = int(self.g.rng.integers(1, len(v) - 1))
            op = self.g.choice(["swap", "drop", "dup", "sub"])
            if op == "swap":
                return v[:i] + v[i + 1] + v[i] + v[i + 2:]
            if op == "drop":
                return v[:i] + v[i + 1:]
            if op == "dup":
                return v[:i] + v[i] + v[i:]
            return v[:i] + self.g.choice(list("aeiourstn")) + v[i + 1:]
        self.apply(col, rate, f, "typo")

    def truncate(self, col, rate, n):
        self.apply(col, rate, lambda v: v[:n], "truncated")

    def variants(self, col, rate, mapping: dict, issue="inconsistent_category_label"):
        self.apply(col, rate, lambda v: self.g.choice(mapping[v]) if v in mapping else v, issue)

    def iban_noise(self, col, spaced=0.10, lower=0.02, bad=0.004):
        is_iban = self.df[col].astype(str).str.match(r"^[A-Z]{2}\d{2}[A-Z0-9]+$")
        self.apply(col, spaced, lambda v: " ".join(v[i:i + 4] for i in range(0, len(v), 4)),
                   "iban_formatting_spaces", is_iban)
        self.apply(col, lower, str.lower, "iban_lowercase", is_iban)

        def corrupt(v):
            d = list(v)
            j = int(self.g.rng.integers(4, len(d)))
            d[j] = str((int(d[j]) + int(self.g.rng.integers(1, 9))) % 10) if d[j].isdigit() else d[j]
            return "".join(d)
        self.apply(col, bad, corrupt, "invalid_iban_checksum", is_iban)

    def custom(self, col, rate, fn, issue, mask=None):
        self.apply(col, rate, fn, issue, mask)


def add_near_duplicates(g: Gen, df: pd.DataFrame, rate: float, id_fn, log: list) -> pd.DataFrame:
    """Re-submitted payments: new transaction id, same parties/amount, seconds later."""
    k = int(len(df) * rate)
    src = g.rng.choice(df.index, size=k, replace=False)
    rows = []
    for i in src:
        r = df.loc[i].copy()
        r["transaction_id"] = id_fn()
        r["created_at"] = r["created_at"] + pd.Timedelta(seconds=int(g.rng.integers(2, 180)))
        r["_rid"] = f"{r['_rid']}_nd"
        rows.append(r)
        log.append({"_rid": r["_rid"], "canonical_field": "*", "issue": "near_duplicate_resubmission",
                    "original_value": df.at[i, "transaction_id"], "noisy_value": r["transaction_id"]})
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def add_exact_duplicates(g: Gen, df: pd.DataFrame, rate: float, log: list) -> pd.DataFrame:
    """Exact duplicate rows inserted directly after the original (double export)."""
    k = int(len(df) * rate)
    src = set(g.rng.choice(df.index, size=k, replace=False).tolist())
    out = []
    for i, r in df.iterrows():
        out.append(r)
        if i in src:
            d = r.copy()
            d["_rid"] = f"{r['_rid']}_dup"
            out.append(d)
            log.append({"_rid": d["_rid"], "canonical_field": "*", "issue": "exact_duplicate_row",
                        "original_value": r["transaction_id"], "noisy_value": r["transaction_id"]})
    return pd.DataFrame(out).reset_index(drop=True)


def finalize(name: str, clean: pd.DataFrame, dirty: pd.DataFrame, log: list, colmap: dict,
             notes: dict, csv_kwargs: dict, meta: dict):
    """Rename to source columns, write data + ground truth."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    rid_to_row = {}
    for pos, rid in enumerate(dirty["_rid"]):
        rid_to_row.setdefault(rid, []).append(pos)
    canon_to_src = {}
    for src, canon in colmap.items():
        if canon:
            canon_to_src.setdefault(canon, []).append(src)

    rows = []
    for e in log:
        f = e["canonical_field"]
        if f == "*":
            src, canon = "*", "*"
        elif f in colmap:                      # work column named like the source column
            src, canon = f, colmap[f]
        else:
            src, canon = "|".join(canon_to_src.get(f, ["?"])), f
        for pos in rid_to_row.get(e["_rid"], []):
            rows.append({"row_number": pos + 2,  # 1-based file line incl. header
                         "transaction_id": dirty.at[pos, "transaction_id"],
                         "source_column": src, "canonical_field": canon, "issue": e["issue"],
                         "original_value": e["original_value"], "noisy_value": e["noisy_value"]})
    nlog = pd.DataFrame(rows).sort_values(["row_number", "source_column"]).reset_index(drop=True)

    # Build the output frame in source column order
    src_cols = list(colmap)
    out = pd.DataFrame({c: dirty[colmap[c]] if colmap[c] and colmap[c] in dirty and c not in meta.get("derived", {})
                        else None for c in src_cols})
    for c, fn in meta.get("derived", {}).items():
        out[c] = fn(dirty)
    out.to_csv(DATA_DIR / f"{name}.csv", index=False, **csv_kwargs)

    clean_cols = [c for c in CANONICAL if c in clean.columns]
    clean[clean_cols].to_csv(GT_DIR / f"{name}_clean.csv", index=False)
    nlog.to_csv(GT_DIR / f"{name}_noise_log.csv", index=False)

    mapping = {
        "dataset": f"data/{name}.csv",
        "description": meta["description"],
        "file_format": {k: v for k, v in csv_kwargs.items()},
        "rows": len(out),
        "unique_transactions": len(clean),
        "columns": [{"source_column": c, "canonical_field": colmap[c],
                     **({"note": notes[c]} if c in notes else {})} for c in src_cols],
        "canonical_fields_not_present": [f for f in CANONICAL if f not in colmap.values()],
    }
    (GT_DIR / f"{name}_column_mapping.json").write_text(json.dumps(mapping, indent=2, ensure_ascii=False))
    print(f"{name}: {len(out):,} rows x {len(out.columns)} cols, {len(nlog):,} injected issues")
    return out, nlog


def to_str_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype(object).where(df.notna(), "")


# --------------------------------------------------------------------------
# Dataset 1 - German bank, SEPA
# --------------------------------------------------------------------------
def build_ds1(g: Gen):
    sepa = ["DE", "AT", "FR", "NL", "BE", "ES", "IT", "PT", "IE", "LU", "PL", "SE", "CH"]
    banks = {cc: [Bank(g, cc) for _ in range(8)] for cc in sepa}
    home = Bank(g, "DE", "RHWB")
    home.bic = "RHWBDEFFXXX"
    customers = []
    for k in range(1800):
        kind = "B" if g.u() < 0.22 else "P"
        p = make_account(g, home)
        p.update(kind=kind, name=person_name(g, "DE") if kind == "P" else company_name(g, "DE"),
                 cid=f"{int(g.rng.integers(1_000_000, 9_999_999))}")
        customers.append(p)
    cweights = zipf_weights(len(customers), 0.6)
    ctry_p = np.array([70, 5, 5, 4, 2, 3, 3, 1, 1, 1, 2, 1, 2], float)
    payees = [make_party(g, g.choice(sepa, p=ctry_p / ctry_p.sum()), banks, "B" if g.u() < .55 else "P")
              for _ in range(4000)]
    for p in payees[:400]:
        if g.u() < 0.25:
            p.update(make_account(g, home))           # on-us payees
            p["country"] = "DE"
    pweights = zipf_weights(len(payees), 0.9)
    people_de = [make_party(g, "DE", banks, "P") for _ in range(1500)]

    recs = []
    msg_counter = 0
    for i in range(N_ROWS):
        c = customers[g.rng.choice(len(customers), p=cweights)]
        cats = CATS_P if c["kind"] == "P" else CATS_B
        cat = g.choice(cats[0], p=cats[1])
        if cat in ("SALA", "P2P"):
            cr = g.choice(people_de)
        elif cat == "SAVG":
            cr = make_account(g, g.choice(banks["DE"])) | {"name": c["name"], "kind": "P"}
        else:
            cr = payees[g.rng.choice(len(payees), p=pweights)]
        ts = sample_ts(g, cat)
        amt = amount_for(g, cat, c["kind"])
        on_us = cr["bic"] == home.bic
        scheme = "INTERNAL" if on_us else ("SCT_INST" if g.u() < (0.55 if amt < 2000 else 0.2) else "SCT")
        if c["kind"] == "B" and cat == "SALA" and not on_us:
            scheme = "SCT"
        booking = ts.normalize() if scheme != "SCT" or ts.hour < 15 else busday(ts, 1)
        value = booking if scheme in ("INTERNAL", "SCT_INST") else busday(booking, 1 if g.u() < 0.95 else 0)
        st, rsn = pick_status(g)
        if scheme == "SCT_INST" and st == "PENDING":
            st = "SETTLED"
        if c["kind"] == "B" and g.u() < 0.6:
            msg_counter += int(g.u() < 0.15)
            msg = f"RHWB-SCT-{ts:%Y%m%d}-{msg_counter:05d}"
        else:
            msg = f"RHWB-{'INST' if scheme == 'SCT_INST' else 'SCT'}-{ts:%Y%m%d%H%M%S}-{g.digits(4)}"
        channel = g.choice(["ONLINE", "MOBILE", "EBICS", "BRANCH", "API"],
                           p=[.35, .45, .05, .05, .10] if c["kind"] == "P" else [.40, .05, .40, .05, .10])
        recs.append({
            "_rid": f"r{i}", "transaction_id": f"TX{ts:%y%m%d}{g.digits(8)}",
            "end_to_end_id": g.choice([f"E2E{g.digits(12)}", f"{g.letters(3)}{ts:%Y%m%d}{g.digits(6)}", "NOTPROVIDED"],
                                      p=[.6, .25, .15]),
            "message_id": msg, "created_at": ts, "booking_date": booking, "value_date": value,
            "amount": amt, "currency": "EUR",
            "fee_amount": 0.0 if scheme != "SCT_INST" or c["kind"] == "P" else 0.25,
            "debtor_name": c["name"], "debtor_account": c["iban"], "debtor_bank_bic": home.bic, "debtor_country": "DE",
            "creditor_name": cr["name"], "creditor_account": cr["iban"], "creditor_bank_bic": cr["bic"],
            "creditor_country": cr["country"], "payment_scheme": scheme, "channel": channel,
            "remittance_info": remittance(g, cat, ts, cr["name"]), "purpose_code": PURPOSE_BY_CAT[cat],
            "charge_bearer": "SLEV", "status": st, "status_reason": rsn, "customer_id": c["cid"],
            "direction": "DBIT",
        })
    clean = pd.DataFrame(recs).sort_values("created_at").reset_index(drop=True)

    # -------- noise --------
    log: list = []
    work = add_near_duplicates(g, clean, 0.004, lambda: f"TX{g.digits(14)}", log)
    work = work.sort_values("created_at").reset_index(drop=True)
    native = work.copy()
    native["created_at"] = work["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3]
    native["booking_date"] = work["booking_date"].dt.strftime("%Y-%m-%d")
    native["value_date"] = work["value_date"].dt.strftime("%Y-%m-%d")
    native["amount"] = work["amount"].map(lambda x: f"{x:.2f}".replace(".", ","))
    native["fee_amount"] = work["fee_amount"].map(lambda x: f"{x:.2f}".replace(".", ","))
    nz = Noise(g, to_str_frame(native))

    # structural missingness: BIC optional for SEPA (IBAN-only), purpose rarely sent by retail
    nz.missing("creditor_bank_bic", 0.38, mask=nz.df["creditor_country"].isin(["DE", "AT", "NL"]),
               issue="missing_structural_bic_optional_in_sepa")
    nz.missing("purpose_code", 0.45, issue="missing_structural_optional_field")
    nz.missing("creditor_country", 0.12)
    nz.missing("remittance_info", 0.04)
    nz.missing("end_to_end_id", 0.02)
    nz.missing("channel", 0.03)
    nz.missing("value_date", 0.008)
    nz.missing("customer_id", 0.005)
    nz.missing("amount", 0.002)
    nz.missing("creditor_name", 0.006)
    nz.missing("status_reason", 0.10, mask=nz.df["status"].isin(["REJECTED", "RETURNED"]))
    # formatting / text noise
    nz.iban_noise("creditor_account", spaced=0.12, lower=0.015, bad=0.005)
    nz.iban_noise("debtor_account", spaced=0.03, lower=0.005, bad=0.001)
    nz.case("creditor_name", 0.08)
    nz.mojibake("creditor_name", 0.06)
    nz.mojibake("debtor_name", 0.03)
    nz.typo("creditor_name", 0.015)
    nz.whitespace("creditor_name", 0.03)
    nz.whitespace("remittance_info", 0.03)
    nz.custom("remittance_info", 0.01, lambda v: v.replace(" ", ";", 1) if " " in v else v + ";",
              "embedded_delimiter_in_text")
    nz.custom("remittance_info", 0.004, lambda v: v + "\nSVWZ+ " + v, "embedded_newline_in_text")
    nz.variants("currency", 0.01, {"EUR": ["eur", "Eur", "EUR ", "€", "EURO"]})
    nz.variants("payment_scheme", 0.03, {"SCT": ["SEPA", "SEPA-CT", "sct"], "SCT_INST": ["INST", "SCT Inst", "SEPA_INSTANT"],
                                         "INTERNAL": ["UMBUCHUNG", "INT"]})
    nz.variants("status", 0.02, {"SETTLED": ["ACSC", "settled", "Gebucht"], "REJECTED": ["RJCT", "rejected"],
                                 "PENDING": ["PDNG"], "RETURNED": ["RTRN"], "CANCELLED": ["CANC"]})
    nz.variants("channel", 0.04, {"MOBILE": ["App", "mobile", "MOBILE_APP"], "ONLINE": ["Online-Banking", "WEB"]})
    nz.variants("creditor_country", 0.03, {cc: [ISO3[cc], CNAME[cc], cc.lower()] for cc in sepa})
    nz.custom("amount", 0.006, lambda v: v.replace(",", "."), "decimal_separator_inconsistent")
    nz.custom("amount", 0.01, lambda v: f"{float(v.replace(',', '.')):,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
              "thousand_separator_inconsistent", nz.df["amount"].str.len() > 6)
    nz.custom("amount", 0.003, lambda v: "-" + v, "negative_amount_sign_error")
    nz.custom("amount", 0.0015, lambda v: g.choice(["0,00", "999999999,99", "0,01"]), "placeholder_or_test_amount")
    nz.custom("booking_date", 0.002, lambda v: g.choice(["1900-01-01", "9999-12-31", "2026-02-30"]),
              "invalid_or_placeholder_date")
    nz.custom("value_date", 0.003, lambda v: pd.Timestamp(v).strftime("%d.%m.%Y"), "date_format_inconsistent")
    nz.custom("debtor_name", 0.002, lambda v: g.choice(["TEST KUNDE", "XXXXXXXX", "Testkunde Mustermann"]),
              "test_record_marker")
    nz.custom("customer_id", 0.03, lambda v: v.zfill(10), "inconsistent_id_padding")
    dirty = add_exact_duplicates(g, nz.df, 0.005, log)
    log += nz.log

    colmap = {
        "MsgId": "message_id", "TxId": "transaction_id", "EndToEndId": "end_to_end_id", "CreDtTm": "created_at",
        "Buchungsdatum": "booking_date", "Valuta": "value_date", "Betrag": "amount", "Whrg": "currency",
        "DbtrNm": "debtor_name", "DbtrAcct": "debtor_account", "DbtrAgt": "debtor_bank_bic",
        "CdtrNm": "creditor_name", "CdtrAcct": "creditor_account", "CdtrAgt": "creditor_bank_bic",
        "CdtrCtry": "creditor_country", "PmtTpInf": "payment_scheme", "Purp": "purpose_code",
        "RmtInf": "remittance_info", "ChrgBr": "charge_bearer", "Entgelt": "fee_amount", "TxSts": "status",
        "StsRsn": "status_reason", "Kanal": "channel", "KdNr": "customer_id", "CdtDbtInd": "direction",
        "Mandant": None, "ExportLauf": None,
    }
    notes = {"Betrag": "Decimal comma (German locale)", "DbtrAcct": "IBAN", "CdtrAcct": "IBAN",
             "Mandant": "Constant tenant id - not a payment attribute",
             "ExportLauf": "Export run id - not a payment attribute",
             "PmtTpInf": "SCT = SEPA Credit Transfer, SCT_INST = SEPA Instant, INTERNAL = on-us book transfer",
             "TxSts": "Native values SETTLED/PENDING/REJECTED/RETURNED/CANCELLED, some ISO codes (ACSC, RJCT ...)"}
    run_ids = {d: f"EXP{d:%Y%m%d}-{g.digits(3)}" for d in pd.to_datetime(clean["booking_date"]).unique()}
    meta = {"description": "Rheinwald Bank AG (DE) - outgoing SEPA credit transfers; ISO 20022 abbreviated + German column names",
            "derived": {"Mandant": lambda d: "0001",
                        "ExportLauf": lambda d: d["booking_date"].map(
                            lambda v: run_ids.get(pd.Timestamp(v), "EXP-UNKNOWN") if _is_iso_date(v) else "EXP-UNKNOWN")}}
    return finalize("ds1_rheinwald_sepa_transfers", clean, dirty, log, colmap, notes,
                    {"sep": ";", "encoding": "utf-8-sig"}, meta)


def _is_iso_date(v) -> bool:
    try:
        return len(v) == 10 and pd.Timestamp(v) is not None and v[4] == "-"
    except Exception:
        return False


# --------------------------------------------------------------------------
# Dataset 2 - UK bank, FPS / BACS / CHAPS
# --------------------------------------------------------------------------
def build_ds2(g: Gen):
    banks = {"GB": [Bank(g, "GB") for _ in range(12)]}
    home = Bank(g, "GB", "TGBK")
    home.bic = "TGBKGB2LXXX"
    customers = []
    for k in range(2000):
        kind = "B" if g.u() < 0.18 else "P"
        p = make_account(g, home)
        p.update(kind=kind, name=person_name(g, "GB") if kind == "P" else company_name(g, "GB"),
                 cid=f"C{int(g.rng.integers(10_000_000, 99_999_999))}",
                 balance=float(g.rng.lognormal(np.log(2500 if kind == "P" else 40000), 0.8)))
        customers.append(p)
    cweights = zipf_weights(len(customers), 0.6)
    payees = [make_party(g, "GB", banks, "B" if g.u() < .55 else "P") for _ in range(4000)]
    for p in payees[:300]:
        if g.u() < 0.15:                              # some popular payees bank with us (on-us)
            p.update(make_account(g, home))
    pweights = zipf_weights(len(payees), 0.9)
    people = [make_party(g, "GB", banks, "P") for _ in range(1500)]

    fail_text = {"AC01": "Invalid account details", "AC04": "Account closed", "AC06": "Account blocked",
                 "AM04": "Insufficient funds", "AM05": "Duplicate payment", "FF01": "Technical error",
                 "MS03": "Rejected by receiving bank", "RR04": "Fraud prevention block",
                 "AG01": "Payment not permitted", "BE04": "Beneficiary details incomplete",
                 "CUST": "Cancelled by customer"}
    recs = []
    for i in range(N_ROWS):
        c = customers[g.rng.choice(len(customers), p=cweights)]
        cats = CATS_P if c["kind"] == "P" else CATS_B
        cat = g.choice(cats[0], p=cats[1])
        if cat in ("SALA", "P2P"):
            cr = g.choice(people)
        elif cat == "SAVG":
            cr = make_account(g, g.choice(banks["GB"])) | {"name": c["name"], "kind": "P"}
        else:
            cr = payees[g.rng.choice(len(payees), p=pweights)]
        ts = sample_ts(g, cat)
        amt = amount_for(g, cat, c["kind"]) * 0.86
        amt = round(amt, 2)
        if cr["bic"] == home.bic and cr.get("bank_code", "")[:2] == home.sort_prefix:
            scheme = "INTERNAL_TRANSFER"
        elif amt > 250_000 or (c["kind"] == "B" and g.u() < 0.06):
            scheme = "CHAPS"
        elif cat == "SALA" and g.u() < 0.7:
            scheme = "BACS_DIRECT_CREDIT"
        elif cat in ("RENT", "SAVG", "LOAR") and g.u() < 0.6:
            scheme = "FPS_STANDING_ORDER"
        elif g.u() < 0.06:
            scheme = "FPS_FORWARD_DATED"
        else:
            scheme = "FPS_SINGLE_IMMEDIATE"
        if scheme == "CHAPS" and amt < 5000:
            amt = round(float(g.rng.lognormal(np.log(80000), 1.0)), 2)
        if scheme in ("FPS_SINGLE_IMMEDIATE", "INTERNAL_TRANSFER", "FPS_STANDING_ORDER"):
            settle = ts.normalize()
        elif scheme == "BACS_DIRECT_CREDIT":
            settle = busday(ts, 2)
        elif scheme == "FPS_FORWARD_DATED":
            settle = busday(ts, int(g.rng.integers(1, 10)))
        else:
            settle = busday(ts, 0 if ts.hour < 17 else 1)
        st, rsn = pick_status(g)
        if scheme == "FPS_FORWARD_DATED" and g.u() < 0.2:
            st, rsn = "PENDING", None
        if c["balance"] < amt and st == "SETTLED" and g.u() < 0.5:
            st, rsn = "REJECTED", "AM04"
        if st == "SETTLED":
            c["balance"] -= amt
        if c["balance"] < 200:  # unseen inbound salary / receipts
            c["balance"] += float(g.rng.lognormal(np.log(3000 if c["kind"] == "P" else 60000), 0.4))
        channel = ("BACS_BUREAU" if scheme == "BACS_DIRECT_CREDIT" else
                   "SCHEDULER" if scheme == "FPS_STANDING_ORDER" else
                   g.choice(["MOBILE_APP", "ONLINE_BANKING", "TELEPHONE", "BRANCH", "OPEN_BANKING_API"],
                            p=[.55, .28, .04, .05, .08] if c["kind"] == "P" else [.15, .60, .03, .07, .15]))
        cop = None
        if scheme in ("FPS_SINGLE_IMMEDIATE", "CHAPS", "FPS_FORWARD_DATED") and channel != "SCHEDULER":
            cop = g.choice(["MATCH", "CLOSE_MATCH", "NO_MATCH", "UNAVAILABLE"], p=[.88, .06, .03, .03])
        ref = remittance(g, cat, ts, cr["name"])
        ref = ref.upper()[:18]   # FPS / BACS reference limit is 18 characters
        recs.append({
            "_rid": f"r{i}", "transaction_id": f"PAY-{ts:%Y%m%d}-{g.digits(7)}",
            "end_to_end_id": f"{g.letters(2)}{g.digits(14)}", "created_at": ts, "value_date": settle,
            "amount": amt, "currency": "GBP", "fee_amount": 25.0 if scheme == "CHAPS" else 0.0,
            "debtor_name": c["name"], "debtor_bank_code": c["bank_code"], "debtor_account": c["account"],
            "creditor_name": cr["name"], "creditor_bank_code": cr["bank_code"], "creditor_account": cr["account"],
            "payment_scheme": scheme, "remittance_info": ref, "channel": channel, "status": st,
            "status_reason": fail_text.get(rsn) if rsn else None, "confirmation_of_payee": cop,
            "customer_id": c["cid"], "balance_after": round(c["balance"], 2), "direction": "DEBIT",
        })
    clean = pd.DataFrame(recs).sort_values("created_at").reset_index(drop=True)

    # -------- noise --------
    log: list = []
    work = add_near_duplicates(g, clean, 0.003, lambda: f"PAY-{g.digits(15)}", log)
    work = work.sort_values("created_at").reset_index(drop=True)
    native = work.copy()
    native["created_date"] = work["created_at"].dt.strftime("%d/%m/%Y")
    native["created_time"] = work["created_at"].dt.strftime("%H:%M:%S")
    native["value_date"] = work["value_date"].dt.strftime("%d/%m/%Y")
    native["amount"] = work["amount"].map(lambda x: f"{x:.2f}")
    native["fee_amount"] = work["fee_amount"].map(lambda x: f"{x:.2f}")
    native["balance_after"] = work["balance_after"].map(lambda x: f"{x:.2f}")
    native["debtor_bank_code"] = work["debtor_bank_code"].map(lambda s: f"{s[:2]}-{s[2:4]}-{s[4:]}")
    native["creditor_bank_code"] = work["creditor_bank_code"].map(lambda s: f"{s[:2]}-{s[2:4]}-{s[4:]}")
    nz = Noise(g, to_str_frame(native))
    NA = ("", "N/A", "NULL", "null", "n/a")

    nz.missing("confirmation_of_payee", 0.05, NA)
    nz.missing("channel", 0.02, NA)
    nz.missing("end_to_end_id", 0.03, NA)
    nz.missing("remittance_info", 0.05, NA)
    nz.missing("balance_after", 0.04, NA)
    nz.missing("creditor_name", 0.01, NA)
    nz.missing("customer_id", 0.006, NA)
    nz.missing("value_date", 0.01, NA, mask=nz.df["status"].isin(["PENDING", "REJECTED", "CANCELLED"]),
               issue="missing_structural_not_settled")
    nz.missing("status_reason", 0.08, NA, mask=nz.df["status"] != "SETTLED")
    nz.missing("created_time", 0.005, NA)
    nz.missing("creditor_bank_code", 0.004, NA)
    nz.missing("amount", 0.002, NA)
    # sort code / account number formatting (Excel artefacts)
    nz.custom("creditor_bank_code", 0.25, lambda v: v.replace("-", ""), "sort_code_format_inconsistent")
    nz.custom("creditor_bank_code", 0.05, lambda v: v.replace("-", " "), "sort_code_format_inconsistent")
    nz.custom("debtor_bank_code", 0.08, lambda v: v.replace("-", ""), "sort_code_format_inconsistent")
    nz.custom("creditor_account", 0.06, lambda v: v.lstrip("0") if v.startswith("0") else v,
              "leading_zeros_stripped", nz.df["creditor_account"].str.startswith("0"))
    nz.custom("creditor_bank_code", 0.04, lambda v: v.replace("-", "").lstrip("0") if v.startswith("0") else v,
              "leading_zeros_stripped", nz.df["creditor_bank_code"].str.startswith("0"))
    nz.custom("debtor_account", 0.05, lambda v: v.lstrip("0"), "leading_zeros_stripped",
              nz.df["debtor_account"].str.startswith("0"))
    nz.custom("creditor_account", 0.002, lambda v: v[:7], "invalid_account_length")
    nz.custom("creditor_account", 0.003, lambda v: f"{float(v):.5E}" if v.isdigit() else v, "scientific_notation")
    # names / text
    nz.case("creditor_name", 0.10)
    nz.case("debtor_name", 0.03)
    nz.typo("creditor_name", 0.02)
    nz.whitespace("creditor_name", 0.04)
    nz.whitespace("payment_scheme", 0.01)
    nz.mojibake("creditor_name", 0.4)
    nz.custom("creditor_name", 0.01, lambda v: v.replace(" ", "  ", 1), "double_space")
    nz.custom("creditor_name", 0.008, lambda v: v.replace("Ltd", "LTD.").replace("Limited", "Ltd"), "legal_suffix_variant")
    # amounts
    nz.custom("amount", 0.01, lambda v: "£" + v, "currency_symbol_in_amount")
    nz.custom("amount", 0.006, lambda v: f"{float(v):,.2f}", "thousand_separator_in_amount",
              nz.df["amount"].map(lambda v: v.replace(".", "").isdigit() and len(v) > 6))
    nz.custom("amount", 0.004, lambda v: "-" + v, "negative_amount_sign_error")
    nz.custom("amount", 0.002, lambda v: g.choice(["0.00", "0.01", "99999999.99"]), "placeholder_or_test_amount")
    nz.custom("amount", 0.003, lambda v: v.rstrip("0").rstrip(".") if "." in v else v, "inconsistent_decimal_places")
    nz.custom("balance_after", 0.01, lambda v: f"{float(v):.4f}" if v.replace(".", "").replace("-", "").isdigit() else v,
              "inconsistent_decimal_places")
    # dates
    nz.custom("created_date", 0.02, lambda v: pd.Timestamp(v[6:] + "-" + v[3:5] + "-" + v[:2]).strftime("%Y-%m-%d"),
              "date_format_inconsistent")
    nz.custom("value_date", 0.015, lambda v: pd.Timestamp(v[6:] + "-" + v[3:5] + "-" + v[:2]).strftime("%m/%d/%Y"),
              "ambiguous_date_us_format", nz.df["value_date"].map(lambda v: len(v) == 10 and int(v[:2]) <= 12))
    nz.custom("created_time", 0.01, lambda v: v[:5], "time_precision_inconsistent")
    nz.custom("value_date", 0.002, lambda v: "01/01/1900", "invalid_or_placeholder_date")
    # categories
    nz.variants("status", 0.04,
                {"SETTLED": ["Completed", "COMPLETE", "SUCCESS", "Settled"], "REJECTED": ["Failed", "FAILED", "DECLINED"],
                 "PENDING": ["Pending", "IN_PROGRESS"], "RETURNED": ["Returned"], "CANCELLED": ["Cancelled", "CANCELED"]})
    nz.variants("channel", 0.05, {"MOBILE_APP": ["Mobile", "iOS", "Android", "mobile"],
                                  "ONLINE_BANKING": ["Web", "IB", "online"], "OPEN_BANKING_API": ["PISP", "OB_API"]})
    nz.variants("payment_scheme", 0.03, {"FPS_SINGLE_IMMEDIATE": ["FPS", "Faster Payment", "SIP"],
                                         "FPS_STANDING_ORDER": ["SO", "Standing Order"],
                                         "BACS_DIRECT_CREDIT": ["BACS", "Bacs"], "CHAPS": ["chaps"]})
    nz.variants("currency", 0.008, {"GBP": ["gbp", "£", "GBP ", "STG"]})
    nz.variants("confirmation_of_payee", 0.03, {"MATCH": ["Y", "FULL_MATCH"], "CLOSE_MATCH": ["PARTIAL"],
                                                "NO_MATCH": ["N"]})
    nz.custom("debtor_name", 0.002, lambda v: g.choice(["TEST CUSTOMER", "Do Not Use", "ZZZ TEST"]),
              "test_record_marker")
    dirty = add_exact_duplicates(g, nz.df, 0.006, log)
    log += nz.log

    rng_dev = {cid: f"dev_{g.rng.bytes(8).hex()}"
               for cid in clean["customer_id"].unique()}
    colmap = {
        "payment_id": "transaction_id", "created_date": "created_at", "created_time": "created_at",
        "customer_number": "customer_id", "payer_name": "debtor_name", "payer_sort_code": "debtor_bank_code",
        "payer_account_number": "debtor_account", "payee_name": "creditor_name",
        "payee_sort_code": "creditor_bank_code", "payee_account_number": "creditor_account",
        "amount": "amount", "currency": "currency", "payment_type": "payment_scheme",
        "payment_reference": "remittance_info", "cop_check": "confirmation_of_payee", "channel": "channel",
        "payment_status": "status", "failure_reason": "status_reason", "settlement_date": "value_date",
        "fee": "fee_amount", "balance_after_payment": "balance_after", "end_to_end_ref": "end_to_end_id",
        "device_id": None, "source_file": None,
    }
    notes = {"created_date": "Date part of created_at (DD/MM/YYYY)", "created_time": "Time part of created_at",
             "payer_sort_code": "UK sort code, mostly NN-NN-NN", "payer_account_number": "8-digit UK account number",
             "payment_reference": "Upper-cased, truncated to 18 chars (FPS/BACS scheme limit)",
             "device_id": "Device fingerprint - not a payment attribute", "source_file": "ETL lineage - not a payment attribute"}
    meta = {"description": "Thamesgate Bank plc (UK) - outgoing Faster Payments / BACS / CHAPS / internal transfers",
            "derived": {
                "created_date": lambda d: d["created_date"], "created_time": lambda d: d["created_time"],
                "device_id": lambda d: [rng_dev.get(c.strip(), "") if ch in ("MOBILE_APP", "Mobile", "iOS", "Android", "mobile")
                                        else "" for c, ch in zip(d["customer_id"], d["channel"])],
                "source_file": lambda d: [f"pay_extract_{str(t)[:7].replace('-', '')}.dat" for t in d["_created_iso"]],
            }}
    dirty["_created_iso"] = dirty["created_at"].astype(str)
    return finalize("ds2_thamesgate_uk_payments", clean, dirty, log, colmap, notes, {"sep": ","}, meta)


# --------------------------------------------------------------------------
# Dataset 3 - US bank, domestic + cross-border
# --------------------------------------------------------------------------
def build_ds3(g: Gen):
    intl = ["GB", "DE", "FR", "NL", "ES", "IT", "IE", "CH", "CA", "MX", "IN", "CN", "HK", "SG", "JP", "AU", "AE", "PL", "SE"]
    banks = {cc: [Bank(g, cc) for _ in range(6)] for cc in intl + ["US"]}
    home = Bank(g, "US", "MRDT")
    home.bic = "MRDTUS33XXX"
    customers = []
    for k in range(1500):
        kind = "B" if g.u() < 0.65 else "P"
        p = make_account(g, home)
        p.update(kind=kind, name=person_name(g, "US") if kind == "P" else company_name(g, "US"),
                 cid=f"{int(g.rng.integers(100000, 999999))}")
        customers.append(p)
    cweights = zipf_weights(len(customers), 0.7)
    cty_p = np.array([45] + [12, 8, 4, 3, 2, 2, 2, 2, 5, 6, 4, 3, 2, 2, 2, 2, 1, 1, 1], float)
    cps = [make_party(g, g.choice(["US"] + intl, p=cty_p / cty_p.sum()), banks, "B" if g.u() < .7 else "P")
           for _ in range(5000)]
    cpw = zipf_weights(len(cps), 0.85)

    recs = []
    for i in range(N_ROWS):
        c = customers[g.rng.choice(len(customers), p=cweights)]
        cp = cps[g.rng.choice(len(cps), p=cpw)]
        outgoing = g.u() < 0.6
        cats = CATS_P if c["kind"] == "P" else CATS_B
        cat = g.choice(cats[0], p=cats[1])
        if not outgoing:
            cat = g.choice(["SUPP", "GDDS", "SALA", "INTC", "OTHR"], p=[.55, .15, .1, .1, .1])
        ts = sample_ts(g, cat)
        domestic = cp["country"] == "US"
        ccy = "USD" if domestic or g.u() < 0.35 else CCY_OF[cp["country"]]
        rate = USD_PER_UNIT[ccy] * (1 + float(g.rng.normal(0, 0.012))) if ccy != "USD" else 1.0
        usd = amount_for(g, cat, c["kind"]) * (2.0 if not domestic else 1.0)
        amt = usd / rate
        amt = float(round(amt)) if ccy == "JPY" else round(amt, 2)
        usd = round(amt * rate, 2)
        if domestic:
            rail = ("FEDWIRE" if usd > 100_000 or g.u() < 0.12 else
                    "RTP" if g.u() < 0.18 and usd < 1_000_000 else "ACH")
        else:
            rail = "SWIFT_MT103" if g.u() < 0.55 else "SWIFT_PACS008"
        chg = None if domestic else g.choice(["SHA", "OUR", "BEN"], p=[.62, .28, .10])
        fee = ({"FEDWIRE": 25.0, "ACH": 0.25, "RTP": 0.50}.get(rail) if outgoing else
               ({"FEDWIRE": 12.0}.get(rail, 0.0)))
        if not domestic:
            fee = {"OUR": 45.0, "SHA": 30.0, "BEN": 0.0}[chg] if outgoing else 15.0
        posting = busday(ts, 0 if ts.hour < 18 else 1)
        value = (posting if rail in ("FEDWIRE", "RTP") else busday(posting, 1) if rail == "ACH"
                 else busday(posting, int(g.rng.choice([0, 1, 2], p=[.3, .5, .2]))))
        st, rsn = pick_status(g, {"ON_HOLD_COMPLIANCE": 0.012 if not domestic else 0.002})
        ours = {"name": c["name"], "account": c["account"], "bic": home.bic, "bank_code": home.routing, "country": "US"}
        theirs = {"name": cp["name"], "account": cp["iban"] or cp["account"], "bic": cp["bic"],
                  "bank_code": cp.get("bank_code") if cp["country"] == "US" else None, "country": cp["country"]}
        dr, cr = (ours, theirs) if outgoing else (theirs, ours)
        uetr = str(uuid.UUID(bytes=g.rng.bytes(16), version=4))
        rmt = remittance(g, cat, ts, cr["name"])
        if rail.startswith("SWIFT"):
            rmt = g.choice([f"/INV/{rmt}", f"/RFB/{rmt}", rmt.upper()])
        elif rail == "ACH":
            rmt = g.choice(["CCD ", "PPD ", "CTX "]) + rmt.upper()
        channel = ({"FEDWIRE": "FED_INBOUND", "ACH": "ACH_INBOUND", "RTP": "RTP_INBOUND"}.get(rail, "SWIFT_INBOUND")
                   if not outgoing else
                   g.choice(["TREASURY_PORTAL", "HOST_TO_HOST", "ONLINE_BANKING", "BRANCH", "API", "MOBILE"],
                            p=[.30, .25, .20, .07, .10, .08] if c["kind"] == "B" else [0, 0, .55, .15, .02, .28]))
        recs.append({
            "_rid": f"r{i}", "transaction_id": f"{ts:%Y%j}{g.digits(9)}", "end_to_end_id": uetr,
            "created_at": ts, "booking_date": posting, "value_date": value,
            "direction": "D" if outgoing else "C", "amount": amt, "currency": ccy,
            "fx_rate": round(rate, 6), "amount_base_ccy": usd, "fee_amount": fee,
            "customer_id": c["cid"],
            "debtor_name": dr["name"], "debtor_account": dr["account"], "debtor_bank_bic": dr["bic"],
            "debtor_bank_code": dr["bank_code"], "debtor_country": dr["country"],
            "creditor_name": cr["name"], "creditor_account": cr["account"], "creditor_bank_bic": cr["bic"],
            "creditor_bank_code": cr["bank_code"], "creditor_country": cr["country"],
            "payment_scheme": rail, "remittance_info": rmt, "purpose_code": PURPOSE_BY_CAT[cat],
            "charge_bearer": chg, "status": st,
            "status_reason": f"{rsn} - {REJECT_REASONS[rsn]}" if rsn else
            ("Sanctions screening - potential name match" if st == "ON_HOLD_COMPLIANCE" else None),
            "channel": channel,
        })
    clean = pd.DataFrame(recs).sort_values("created_at").reset_index(drop=True)

    # -------- noise --------
    log: list = []
    work = add_near_duplicates(g, clean, 0.003, lambda: f"2025{g.digits(12)}", log)
    work = work.sort_values("created_at").reset_index(drop=True)
    native = work.copy()
    native["created_at"] = work["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    native["booking_date"] = work["booking_date"].dt.strftime("%d-%b-%Y").str.upper()
    native["value_date"] = work["value_date"].dt.strftime("%Y%m%d")
    native["amount"] = [f"{a:,.0f}" if c == "JPY" else f"{a:,.2f}" for a, c in zip(work["amount"], work["currency"])]
    native["amount_base_ccy"] = work["amount_base_ccy"].map(lambda x: f"{x:.2f}")
    native["fx_rate"] = work["fx_rate"].map(lambda x: f"{x:.6f}")
    native["fee_amount"] = work["fee_amount"].map(lambda x: f"{x:.2f}")
    nz = Noise(g, to_str_frame(native))
    NA = ("", "-", "n/a", "NONE", "?")

    nz.missing("fx_rate", 0.6, ("", "1", "1.000000"), mask=nz.df["currency"] == "USD",
               issue="structural_rate_for_base_ccy_inconsistent")
    nz.missing("purpose_code", 0.35, NA)
    nz.missing("debtor_country", 0.06, NA)
    nz.missing("creditor_country", 0.05, NA)
    nz.missing("creditor_bank_bic", 0.15, NA, mask=nz.df["payment_scheme"].isin(["ACH", "RTP", "FEDWIRE"]),
               issue="missing_structural_bic_not_needed_domestic")
    nz.missing("remittance_info", 0.04, NA)
    nz.missing("channel", 0.03, NA)
    nz.missing("amount_base_ccy", 0.01, NA)
    nz.missing("debtor_account", 0.006, NA)
    nz.missing("creditor_account", 0.004, NA)
    nz.missing("customer_id", 0.01, NA)
    nz.missing("status_reason", 0.12, NA, mask=nz.df["status"] != "SETTLED")
    nz.missing("end_to_end_id", 0.05, NA, mask=nz.df["payment_scheme"] == "ACH", issue="missing_structural_uetr_not_used_on_ach")
    # names / identifiers
    nz.case("creditor_name", 0.15)
    nz.case("debtor_name", 0.12)
    nz.typo("creditor_name", 0.015)
    nz.typo("debtor_name", 0.01)
    nz.mojibake("creditor_name", 0.08)
    nz.mojibake("debtor_name", 0.08)
    nz.whitespace("debtor_name", 0.03)
    nz.custom("debtor_name", 0.03, lambda v: v[:20], "truncated_name_field_length",
              nz.df["debtor_name"].str.len() > 20)
    nz.custom("creditor_name", 0.01, lambda v: f"{v}, {g.digits(3)} MAIN ST", "address_concatenated_into_name")
    nz.iban_noise("creditor_account", spaced=0.06, lower=0.01, bad=0.004)
    nz.iban_noise("debtor_account", spaced=0.06, lower=0.01, bad=0.004)
    nz.custom("creditor_bank_bic", 0.08, lambda v: v[:8] if len(v) == 11 else v + "XXX", "bic_8_vs_11_chars")
    nz.custom("creditor_bank_bic", 0.01, str.lower, "bic_lowercase")
    nz.custom("creditor_bank_code", 0.03, lambda v: v.lstrip("0") or v, "leading_zeros_stripped",
              nz.df["creditor_bank_code"].str.startswith("0"))
    nz.custom("end_to_end_id", 0.02, str.upper, "uuid_case_inconsistent")
    nz.custom("end_to_end_id", 0.01, lambda v: v.replace("-", ""), "uuid_hyphens_removed")
    # amounts
    nz.custom("amount", 0.02, lambda v: "$" + v, "currency_symbol_in_amount", nz.df["currency"] == "USD")
    nz.custom("amount", 0.01, lambda v: v.replace(",", ""), "thousand_separator_inconsistent")
    nz.custom("amount", 0.008, lambda v: f"({v})", "accounting_negative_parentheses", nz.df["direction"] == "D")
    nz.custom("amount", 0.006, lambda v: "-" + v, "signed_amount_mixed_with_indicator", nz.df["direction"] == "D")
    nz.custom("amount", 0.002, lambda v: g.choice(["0.00", "9,999,999,999.99", "0.01"]), "placeholder_or_test_amount")
    nz.custom("amount_base_ccy", 0.002, lambda v: f"{float(v) * 100:.2f}", "outlier_unit_error_cents")
    nz.custom("fx_rate", 0.005, lambda v: f"{1 / float(v):.6f}" if float(v) not in (0, 1) else v,
              "fx_rate_inverted", nz.df["currency"] != "USD")
    # dates
    nz.custom("booking_date", 0.04, lambda v: pd.Timestamp(v).strftime("%m/%d/%Y"), "date_format_inconsistent")
    nz.custom("booking_date", 0.01, lambda v: str((pd.Timestamp(v) - pd.Timestamp("1899-12-30")).days),
              "excel_serial_date")
    nz.custom("value_date", 0.02, lambda v: f"{v[:4]}-{v[4:6]}-{v[6:]}", "date_format_inconsistent")
    nz.custom("value_date", 0.003, lambda v: "00000000", "invalid_or_placeholder_date")
    nz.custom("created_at", 0.02, lambda v: v[:19].replace(" ", "T") + "Z", "timestamp_format_inconsistent")
    nz.custom("created_at", 0.002, lambda v: "1970-01-01 00:00:00.000000", "epoch_default_timestamp")
    # categories
    country_variants = {cc: [ISO3[cc], CNAME[cc], CNAME[cc].upper()] for cc in ISO3}
    nz.variants("creditor_country", 0.06, country_variants)
    nz.variants("debtor_country", 0.06, country_variants)
    nz.variants("currency", 0.01, {"USD": ["usd", "US$", "$", "USD "], "EUR": ["eur", "€"], "GBP": ["gbp", "£"],
                                   "JPY": ["YEN", "¥"], "CNY": ["RMB", "CNH"]})
    nz.variants("payment_scheme", 0.04, {"SWIFT_MT103": ["MT103", "SWIFT", "Wire - Intl"],
                                         "SWIFT_PACS008": ["pacs.008", "SWIFT MX", "Wire - Intl"],
                                         "FEDWIRE": ["Fed Wire", "WIRE", "FED"], "ACH": ["NACHA", "ach"],
                                         "RTP": ["Real-Time Payment", "TCH RTP"]})
    nz.variants("status", 0.03, {"SETTLED": ["POSTED", "Completed", "COMP", "settled"], "REJECTED": ["REJ", "Rejected"],
                                 "ON_HOLD_COMPLIANCE": ["OFAC HOLD", "HOLD"], "RETURNED": ["RTN"], "PENDING": ["PEND"]})
    nz.variants("direction", 0.03, {"D": ["DR", "Debit", "-"], "C": ["CR", "Credit", "+"]})
    nz.variants("charge_bearer", 0.04, {"SHA": ["SHAR", "shared"], "OUR": ["DEBT"], "BEN": ["CRED"]})
    nz.variants("purpose_code", 0.06, {"SUPP": ["Supplier payment", "Goods"], "SALA": ["Payroll"],
                                       "INTC": ["Intercompany"], "TAXS": ["Tax"], "RENT": ["Rent"]})
    nz.custom("debtor_name", 0.002, lambda v: g.choice(["TEST ACCOUNT", "QA USER 01", "DUMMY CORP"]), "test_record_marker")
    dirty = add_exact_duplicates(g, nz.df, 0.005, log)
    log += nz.log

    colmap = {
        "Txn ID": "transaction_id", "UETR": "end_to_end_id", "Entry Timestamp (UTC)": "created_at",
        "Posting Date": "booking_date", "Value Dt": "value_date", "Dr/Cr": "direction",
        "Txn Amount": "amount", "Txn Ccy": "currency", "Exch Rate": "fx_rate", "USD Equiv": "amount_base_ccy",
        "Fee Amt": "fee_amount", "CIF": "customer_id",
        "Ordering Customer": "debtor_name", "Ordering Acct": "debtor_account", "Ordering Inst BIC": "debtor_bank_bic",
        "Ordering Inst ABA": "debtor_bank_code", "Orig Ctry": "debtor_country",
        "Beneficiary": "creditor_name", "Bene Acct / IBAN": "creditor_account", "Bene Bank BIC": "creditor_bank_bic",
        "Bene Bank ABA": "creditor_bank_code", "Bene Ctry": "creditor_country",
        "Rail": "payment_scheme", "Details of Payment": "remittance_info", "Purpose Of Pmt": "purpose_code",
        "Charges": "charge_bearer", "Txn Status": "status", "Return/Reject Reason": "status_reason",
        "Source Channel": "channel", "Branch Code": None, "Ops User": None, "Batch #": None,
    }
    notes = {"Dr/Cr": "D = outgoing (bank customer is the ordering party), C = incoming (bank customer is the beneficiary)",
             "CIF": "Bank customer; is the debtor on D rows and the creditor on C rows",
             "Txn Amount": "Thousands separators; JPY without decimals",
             "Posting Date": "DD-MON-YYYY", "Value Dt": "YYYYMMDD",
             "Exch Rate": "USD per 1 unit of Txn Ccy", "Charges": "SWIFT field 71A (SHA/OUR/BEN); empty for domestic rails",
             "Ordering Inst ABA": "US ABA routing number, only for US banks",
             "Bene Bank ABA": "US ABA routing number, only for US banks",
             "Bene Acct / IBAN": "IBAN for IBAN countries, local account number elsewhere",
             "Branch Code": "Booking branch - not a payment attribute", "Ops User": "Operator id - not a payment attribute",
             "Batch #": "Processing batch - not a payment attribute"}
    branch = {cid: g.choice(["001", "002", "014", "027", "033", "105"]) for cid in clean["customer_id"].unique()}
    meta = {"description": "Meridian Trust Bank (US) - incoming and outgoing domestic (ACH/Fedwire/RTP) and cross-border SWIFT payments",
            "derived": {"Branch Code": lambda d: [branch.get(x.strip(), "") for x in d["customer_id"]],
                        "Ops User": lambda d: [g.choice(["SYSTEM", "SYSTEM", "SYSTEM", "jmorales", "kpatel", "ops_batch"])
                                               for _ in range(len(d))],
                        "Batch #": lambda d: [f"B{zlib.crc32(str(t)[:13].encode()) % 10**6:06d}" for t in d["_created_iso"]]}}
    dirty["_created_iso"] = dirty["created_at"].astype(str)
    return finalize("ds3_meridian_us_wires_ach", clean, dirty, log, colmap, notes, {"sep": ","}, meta)


if __name__ == "__main__":
    build_ds1(Gen(SEED + 1))
    build_ds2(Gen(SEED + 2))
    build_ds3(Gen(SEED + 3))
