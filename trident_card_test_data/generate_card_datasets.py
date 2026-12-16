#!/usr/bin/env python3
"""
Synthetic CARD payment datasets for testing Trident.

Three ~10,000-row datasets that describe card payments seen from three
different places in the card value chain, each with its own naming
conventions, formats, noise and missingness:

  ds4  Hellas Mutual Bank (GR issuer)   - authorisation log, ISO 8583 data-element
                                          names, amounts in minor units, numeric
                                          currency codes, fraud labels
  ds5  Northlight Payments (UK acquirer)- merchant transaction export from a PSP,
                                          camelCase names, fees, refunds, captures,
                                          chargebacks, 3-D Secure results
  ds6  Great Plains Card Bank (US)      - credit-card statement ledger, "Title Case"
                                          names, posted transactions only, payments,
                                          interest, fees, disputes, fraud claims

Ground truth written next to the data (same layout as the A2A datasets):

  ground_truth/<ds>_column_mapping.json   source column -> canonical field
  ground_truth/<ds>_clean.csv             noise-free records, canonical names
                                          (+ `_true_fraud`, the real fraud label)
  ground_truth/<ds>_noise_log.csv         every injected issue (row, column)

Only numpy + pandas are required; output is deterministic (fixed seed).
All people, merchants, banks, BINs and identifiers are fictitious; card
numbers are always masked (no full PANs are generated).
"""
from __future__ import annotations

import json
import string
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261217
N_ROWS = 10_000
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GT_DIR = ROOT / "ground_truth"

# --------------------------------------------------------------------------
# Canonical card-payment schema
# --------------------------------------------------------------------------
CANONICAL = {
    "transaction_id": "Unique identifier of the record in the source system",
    "original_transaction_id": "Reference to the original transaction (for refunds, captures, reversals, voids)",
    "message_type": "ISO 8583 message type indicator (0100, 0200, 0400 ...)",
    "transaction_type": "Purchase, refund, cash withdrawal, capture, payment, fee ...",
    "transaction_timestamp": "Date/time of the transaction (system or UTC time)",
    "transaction_local_datetime": "Date/time at the merchant / terminal (local time)",
    "posting_date": "Date the transaction was settled / posted",
    "amount": "Amount in transaction currency",
    "currency": "Transaction currency (ISO 4217 alpha or numeric)",
    "billing_amount": "Amount in the cardholder's billing currency",
    "billing_currency": "Cardholder billing currency",
    "fx_rate": "Conversion rate transaction -> billing currency",
    "cardholder_fee": "Fee charged to the cardholder (e.g. foreign transaction fee)",
    "settlement_amount": "Amount settled to the merchant",
    "settlement_currency": "Merchant settlement currency",
    "interchange_fee": "Interchange fee",
    "scheme_fee": "Card scheme fee",
    "acquirer_fee": "Acquirer / PSP markup or merchant service charge",
    "net_settlement_amount": "Amount paid out to the merchant after fees",
    "tip_amount": "Gratuity included in the amount",
    "cashback_amount": "Cash-back included in the amount",
    "card_pan_masked": "Masked card number",
    "card_bin": "Bank identification number (first 6/8 digits)",
    "card_last4": "Last four digits of the card number",
    "card_expiry": "Card expiry date",
    "card_scheme": "Card network (Visa, Mastercard, Amex ...)",
    "card_type": "Funding source: debit, credit, prepaid",
    "card_product": "Card product / tier",
    "issuer_country": "Country of the card issuer",
    "cardholder_name": "Name of the cardholder",
    "customer_id": "Issuer customer identifier",
    "account_id": "Card account identifier",
    "merchant_id": "Merchant identifier (MID / card acceptor id)",
    "merchant_name": "Merchant name",
    "merchant_name_location": "Combined merchant name + location descriptor (ISO 8583 DE43 / statement descriptor)",
    "merchant_city": "Merchant city",
    "merchant_state": "Merchant state / region",
    "merchant_postcode": "Merchant postal code",
    "merchant_country": "Merchant country",
    "mcc": "Merchant category code (ISO 18245)",
    "merchant_category": "Human-readable spend category",
    "terminal_id": "Terminal identifier",
    "store_id": "Merchant store / outlet identifier",
    "acquirer_id": "Acquiring institution identifier",
    "order_reference": "Merchant's own order / receipt reference",
    "channel": "POS, e-commerce, ATM, MOTO",
    "pos_entry_mode": "How the card data was captured (chip, contactless, magstripe, e-com, keyed, card-on-file)",
    "card_present": "Card present indicator",
    "wallet_type": "Digital wallet / token requestor",
    "recurring_indicator": "Recurring / card-on-file / merchant-initiated indicator",
    "eci": "Electronic commerce indicator",
    "three_ds_version": "3-D Secure protocol version",
    "liability_shift": "Whether fraud liability shifted to the issuer",
    "sca_exemption": "PSD2 SCA exemption applied",
    "cvv_result": "CVV2 / CVC verification result",
    "avs_result": "Address verification result",
    "auth_code": "Authorisation (approval) code",
    "response_code": "ISO 8583 response code",
    "response_status": "Approved / declined / refused status",
    "decline_reason": "Human-readable decline / refusal reason",
    "rrn": "Retrieval reference number",
    "stan": "System trace audit number",
    "arn": "Acquirer reference number",
    "ip_address": "Shopper IP address",
    "shopper_country": "Country of the shopper (IP / billing)",
    "risk_score": "Fraud risk score",
    "fraud_flag": "Confirmed / reported fraud indicator",
    "fraud_reported_date": "Date fraud was reported",
    "chargeback_flag": "Chargeback / dispute indicator or status",
    "chargeback_reason": "Chargeback / dispute reason",
    "chargeback_date": "Date of the chargeback / dispute",
    "available_balance": "Available credit / balance after the transaction",
}

# --------------------------------------------------------------------------
# Reference data (fictitious)
# --------------------------------------------------------------------------
EN_FIRST = ["James", "Oliver", "Emily", "Sophie", "Thomas", "Charlotte", "Daniel", "Amelia", "Harry", "Grace",
            "Jack", "Olivia", "William", "Chloe", "George", "Lucy", "Michael", "Sarah", "David", "Emma",
            "Liam", "Aoife", "Priya", "Mohammed", "Fatima", "Noah", "Ava", "Ethan", "Mia", "Lucas"]
EN_LAST = ["Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Johnson", "Davies", "Patel", "Evans",
           "Thomas", "Roberts", "Walker", "Wright", "Robinson", "Thompson", "O'Brien", "Murphy", "Kelly",
           "Khan", "Hughes", "Edwards", "Green", "Hall", "Clarke", "Garcia", "Miller", "Davis", "Martinez",
           "Anderson", "Lee", "Nguyen", "Hernández", "Peña", "Kowalski", "Rossi"]
GR_FIRST = ["Giorgos", "Maria", "Dimitris", "Eleni", "Nikos", "Katerina", "Kostas", "Sofia", "Ioannis",
            "Anna", "Panagiotis", "Vasiliki", "Christos", "Georgia", "Alexandros", "Despoina", "Spyros",
            "Angeliki", "Thanasis", "Evangelia"]
GR_SURNAMES = [("Papadopoulos", "ΠΑΠΑΔΟΠΟΥΛΟΣ"), ("Georgiou", "ΓΕΩΡΓΙΟΥ"), ("Nikolaou", "ΝΙΚΟΛΑΟΥ"),
               ("Ioannou", "ΙΩΑΝΝΟΥ"), ("Vlachos", "ΒΛΑΧΟΣ"), ("Pappas", "ΠΑΠΠΑΣ"), ("Oikonomou", "ΟΙΚΟΝΟΜΟΥ"),
               ("Dimitriou", "ΔΗΜΗΤΡΙΟΥ"), ("Konstantinou", "ΚΩΝΣΤΑΝΤΙΝΟΥ"), ("Karagiannis", "ΚΑΡΑΓΙΑΝΝΗΣ"),
               ("Makris", "ΜΑΚΡΗΣ"), ("Christodoulou", "ΧΡΙΣΤΟΔΟΥΛΟΥ"), ("Antoniou", "ΑΝΤΩΝΙΟΥ"),
               ("Athanasiou", "ΑΘΑΝΑΣΙΟΥ")]
GR_SHOP = {"5462": ("Fournos", "ΦΟΥΡΝΟΣ"), "5812": ("Taverna", "ΤΑΒΕΡΝΑ"), "5411": ("Pantopoleio", "ΠΑΝΤΟΠΩΛΕΙΟ"),
           "5912": ("Farmakeio", "ΦΑΡΜΑΚΕΙΟ"), "5813": ("Kafeneio", "ΚΑΦΕΝΕΙΟ"), "5814": ("Souvlaki", "ΣΟΥΒΛΑΚΙ")}

CO_A = ["Nordic", "Alpine", "Bluewater", "Harbor", "Summit", "Vertex", "Atlas", "Granite", "Silverline", "Oakridge",
        "Maple", "Brightway", "Delta", "Pioneer", "Crescent", "Evergreen", "Horizon", "Keystone", "Lumen", "Orion",
        "Redwood", "Northgate", "Sunrise", "Polaris", "Cobalt", "Riverside", "Olive Tree", "Aegean", "Meadow",
        "Copper", "Lighthouse", "Juniper", "Willow", "Saffron", "Marble", "Cedar"]

# mcc: (description, category, base amount EUR, sigma, ecom share, recurring share, spend weight, hour profile)
MCC = {
    "5411": ("Grocery Stores, Supermarkets", "Groceries", 38, 0.8, .06, 0, 18, "retail"),
    "5812": ("Eating Places, Restaurants", "Dining", 36, 0.7, .03, 0, 10, "dining"),
    "5814": ("Fast Food Restaurants", "Dining", 11, 0.5, .15, 0, 9, "dining"),
    "5813": ("Bars, Taverns, Nightclubs", "Dining", 24, 0.7, 0, 0, 3, "night"),
    "5462": ("Bakeries", "Groceries", 6, 0.5, 0, 0, 4, "retail"),
    "5541": ("Service Stations", "Fuel", 52, 0.4, 0, 0, 6, "retail"),
    "5912": ("Drug Stores, Pharmacies", "Health", 21, 0.8, .06, 0, 4, "retail"),
    "5311": ("Department Stores", "Shopping", 62, 0.9, .25, 0, 3, "retail"),
    "5651": ("Family Clothing Stores", "Shopping", 55, 0.8, .45, 0, 4, "retail"),
    "5732": ("Electronics Stores", "Electronics", 150, 1.0, .55, 0, 2, "retail"),
    "5999": ("Miscellaneous Retail", "Shopping", 28, 1.0, .55, 0, 4, "retail"),
    "5977": ("Cosmetic Stores", "Shopping", 26, 0.7, .45, 0, 1.5, "retail"),
    "5942": ("Book Stores", "Shopping", 21, 0.6, .5, 0, 1, "retail"),
    "5944": ("Jewelry Stores", "Shopping", 260, 1.0, .3, 0, .3, "retail"),
    "4121": ("Taxicabs, Limousines", "Transport", 15, 0.6, .65, 0, 4, "night"),
    "4111": ("Commuter Transport", "Transport", 3.2, 0.4, .1, 0, 6, "commute"),
    "4511": ("Airlines", "Travel", 230, 0.8, .95, 0, 1, "online"),
    "7011": ("Hotels, Motels, Resorts", "Travel", 160, 0.8, .6, 0, 1, "retail"),
    "7512": ("Car Rental Agencies", "Travel", 130, 0.6, .7, 0, .4, "retail"),
    "5815": ("Digital Goods - Media", "Digital", 9, 0.4, 1, .65, 3, "online"),
    "5816": ("Digital Goods - Games", "Digital", 17, 1.0, 1, .1, 1.5, "online"),
    "5734": ("Computer Software Stores", "Digital", 32, 0.9, 1, .4, .8, "online"),
    "4899": ("Cable, Satellite, Pay TV", "Subscriptions", 13, 0.3, 1, .95, 2, "online"),
    "4814": ("Telecommunication Services", "Utilities", 33, 0.4, .85, .8, 2, "online"),
    "4900": ("Utilities", "Utilities", 80, 0.5, .9, .7, 1.5, "online"),
    "7997": ("Clubs, Fitness", "Health", 36, 0.3, .6, .9, 1, "retail"),
    "8011": ("Doctors", "Health", 75, 0.6, .1, 0, 1, "retail"),
    "0742": ("Veterinary Services", "Pets", 70, 0.6, .05, 0, .5, "retail"),
    "7832": ("Motion Picture Theaters", "Entertainment", 13, 0.4, .5, 0, 1.5, "night"),
    "4829": ("Money Transfer", "Transfers", 170, 1.0, .9, 0, .4, "online"),
    "9399": ("Government Services", "Government", 50, 0.8, .7, 0, .6, "retail"),
    "6011": ("Automated Cash Disbursements", "Cash", 100, 0.6, 0, 0, 4, "retail"),
}
MCC_NOUN = {"5411": ["Market", "Supermarket", "Foods", "Grocer"], "5812": ["Bistro", "Kitchen", "Grill", "Trattoria"],
            "5814": ["Burger", "Pizza", "Wraps", "Sandwich Bar"], "5813": ["Bar", "Pub", "Lounge"],
            "5462": ["Bakery", "Bakehouse"], "5541": ["Fuel", "Petroleum", "Service Station"],
            "5912": ["Pharmacy", "Chemist"], "5311": ["Department Store"], "5651": ["Clothing", "Apparel", "Fashion"],
            "5732": ["Electronics", "Tech"], "5999": ["Store", "Goods", "Trading"], "5977": ["Beauty", "Cosmetics"],
            "5942": ["Books", "Bookshop"], "5944": ["Jewellers"], "4121": ["Taxi", "Cabs", "Rides"],
            "4111": ["Transit", "Metro", "Bus Co"], "4511": ["Air", "Airways"], "7011": ["Hotel", "Resort", "Suites"],
            "7512": ["Car Rental", "Rent-a-Car"], "5815": ["Stream", "Music"], "5816": ["Games", "Play"],
            "5734": ["Software", "Apps"], "4899": ["TV", "Streaming"], "4814": ["Mobile", "Telecom"],
            "4900": ["Energy", "Power"], "7997": ["Fitness", "Gym"], "8011": ["Medical Centre", "Clinic"],
            "0742": ["Vet Clinic", "Veterinary"], "7832": ["Cinema"], "4829": ["Money Transfer", "Remit"],
            "9399": ["Municipal Services", "Licensing Office"], "6011": ["ATM"]}
HOURS = {
    "retail": [.1, .05, .05, .05, .05, .1, .3, 1, 2.5, 4, 5.5, 6, 6.5, 6, 5.5, 5.5, 6, 6.5, 6, 5, 3.5, 2, 1, .4],
    "dining": [.6, .3, .1, .05, .05, .1, .3, 1, 2, 2, 2.5, 4, 7, 6.5, 3, 2, 2, 3, 5, 7, 7, 5, 3, 1.5],
    "night": [4, 3, 2, 1, .3, .1, .1, .1, .1, .1, .2, .3, .5, .5, .5, .5, .8, 1.5, 3, 4, 5, 6, 6, 5],
    "commute": [.1, .05, .05, .05, .2, 1, 4, 8, 7, 3, 2, 2, 2, 2, 2, 2.5, 4, 7, 6, 3, 2, 1.5, 1, .5],
    "online": [1.5, 1, .6, .4, .3, .4, .8, 1.5, 2.5, 3, 3.5, 3.5, 4, 3.8, 3.5, 3.5, 3.8, 4, 4.5, 5.5, 6, 6, 5, 3],
    "fraud": [3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3],
}
CITIES = {
    "GR": ["Athens", "Thessaloniki", "Patras", "Heraklion", "Larissa", "Volos", "Ioannina", "Chania", "Rhodes",
           "Kalamata", "Piraeus", "Glyfada", "Marousi", "Kifisia", "Chalandri"],
    "GB": ["London", "Manchester", "Birmingham", "Leeds", "Glasgow", "Bristol", "Edinburgh", "Liverpool", "Cardiff",
           "Brighton", "Oxford", "Cambridge", "Newcastle", "Nottingham", "York"],
    "IE": ["Dublin", "Cork", "Galway", "Limerick"], "DE": ["Berlin", "Munich", "Hamburg", "Frankfurt"],
    "IT": ["Rome", "Milan", "Florence", "Venice"], "FR": ["Paris", "Lyon", "Nice"], "ES": ["Madrid", "Barcelona", "Malaga"],
    "NL": ["Amsterdam", "Rotterdam"], "CY": ["Nicosia", "Limassol", "Larnaca"], "CH": ["Zurich", "Geneva"],
    "TR": ["Istanbul", "Izmir"], "BG": ["Sofia", "Plovdiv"], "AT": ["Vienna"], "PT": ["Lisbon", "Porto"],
    "LU": ["Luxembourg"], "CA": ["Toronto", "Vancouver"], "MX": ["Cancun", "Mexico City"], "JP": ["Tokyo", "Osaka"],
    "AE": ["Dubai", "Abu Dhabi"], "HK": ["Hong Kong"], "SG": ["Singapore"], "PL": ["Warsaw", "Krakow"],
}
US_CITIES = [("Austin", "TX", "78701", "America/Chicago"), ("Dallas", "TX", "75201", "America/Chicago"),
             ("Denver", "CO", "80202", "America/Denver"), ("Seattle", "WA", "98101", "America/Los_Angeles"),
             ("Chicago", "IL", "60601", "America/Chicago"), ("Columbus", "OH", "43215", "America/New_York"),
             ("Phoenix", "AZ", "85004", "America/Phoenix"), ("Atlanta", "GA", "30303", "America/New_York"),
             ("Boston", "MA", "02108", "America/New_York"), ("Portland", "OR", "97204", "America/Los_Angeles"),
             ("Nashville", "TN", "37203", "America/Chicago"), ("Minneapolis", "MN", "55401", "America/Chicago"),
             ("Raleigh", "NC", "27601", "America/New_York"), ("San Diego", "CA", "92101", "America/Los_Angeles"),
             ("Miami", "FL", "33131", "America/New_York"), ("Omaha", "NE", "68102", "America/Chicago"),
             ("Kansas City", "MO", "64105", "America/Chicago"), ("Salt Lake City", "UT", "84111", "America/Denver"),
             ("Newark", "NJ", "07102", "America/New_York"), ("Hartford", "CT", "06103", "America/New_York"),
             ("Providence", "RI", "02903", "America/New_York"), ("Portland", "ME", "04101", "America/New_York"),
             ("Madison", "WI", "53703", "America/Chicago"), ("New York", "NY", "10001", "America/New_York"),
             ("Las Vegas", "NV", "89101", "America/Los_Angeles"), ("Orlando", "FL", "32801", "America/New_York")]
STATE_NAME = {"TX": "Texas", "CO": "Colorado", "WA": "Washington", "IL": "Illinois", "OH": "Ohio", "AZ": "Arizona",
              "GA": "Georgia", "MA": "Massachusetts", "OR": "Oregon", "TN": "Tennessee", "MN": "Minnesota",
              "NC": "North Carolina", "CA": "California", "FL": "Florida", "NE": "Nebraska", "MO": "Missouri",
              "UT": "Utah", "NJ": "New Jersey", "CT": "Connecticut", "RI": "Rhode Island", "ME": "Maine",
              "WI": "Wisconsin", "NY": "New York", "NV": "Nevada"}
TZ = {"GR": "Europe/Athens", "GB": "Europe/London", "IE": "Europe/Dublin", "DE": "Europe/Berlin", "IT": "Europe/Rome",
      "FR": "Europe/Paris", "ES": "Europe/Madrid", "NL": "Europe/Amsterdam", "CY": "Asia/Nicosia",
      "CH": "Europe/Zurich", "TR": "Europe/Istanbul", "BG": "Europe/Sofia", "AT": "Europe/Vienna",
      "PT": "Europe/Lisbon", "LU": "Europe/Luxembourg", "CA": "America/Toronto", "MX": "America/Cancun",
      "JP": "Asia/Tokyo", "AE": "Asia/Dubai", "HK": "Asia/Hong_Kong", "SG": "Asia/Singapore", "PL": "Europe/Warsaw",
      "US": "America/New_York"}
CCY = {"GR": "EUR", "DE": "EUR", "IT": "EUR", "FR": "EUR", "ES": "EUR", "NL": "EUR", "IE": "EUR", "CY": "EUR",
       "AT": "EUR", "PT": "EUR", "LU": "EUR", "GB": "GBP", "US": "USD", "CH": "CHF", "TR": "TRY", "BG": "BGN",
       "CA": "CAD", "MX": "MXN", "JP": "JPY", "AE": "AED", "HK": "HKD", "SG": "SGD", "PL": "PLN"}
CCY_NUM = {"EUR": "978", "GBP": "826", "USD": "840", "CHF": "756", "TRY": "949", "BGN": "975", "CAD": "124",
           "MXN": "484", "JPY": "392", "AED": "784", "HKD": "344", "SGD": "702", "PLN": "985"}
USD_PER = {"EUR": 1.08, "GBP": 1.27, "USD": 1.0, "CHF": 1.13, "TRY": 0.029, "BGN": 0.552, "CAD": 0.73,
           "MXN": 0.055, "JPY": 0.0067, "AED": 0.2723, "HKD": 0.128, "SGD": 0.74, "PLN": 0.25}
ISO3 = {"GR": "GRC", "GB": "GBR", "US": "USA", "IE": "IRL", "DE": "DEU", "IT": "ITA", "FR": "FRA", "ES": "ESP",
        "NL": "NLD", "CY": "CYP", "CH": "CHE", "TR": "TUR", "BG": "BGR", "AT": "AUT", "PT": "PRT", "LU": "LUX",
        "CA": "CAN", "MX": "MEX", "JP": "JPN", "AE": "ARE", "HK": "HKG", "SG": "SGP", "PL": "POL"}
CNAME = {"GR": "Greece", "GB": "United Kingdom", "US": "United States", "IE": "Ireland", "DE": "Germany",
         "IT": "Italy", "FR": "France", "ES": "Spain", "NL": "Netherlands", "CY": "Cyprus", "CH": "Switzerland",
         "TR": "Turkey", "BG": "Bulgaria", "AT": "Austria", "PT": "Portugal", "LU": "Luxembourg", "CA": "Canada",
         "MX": "Mexico", "JP": "Japan", "AE": "United Arab Emirates", "HK": "Hong Kong", "SG": "Singapore",
         "PL": "Poland"}
RESP_TEXT = {"00": "Approved", "05": "Do not honour", "51": "Insufficient funds", "54": "Expired card",
             "55": "Incorrect PIN", "14": "Invalid card number", "61": "Exceeds withdrawal amount limit",
             "65": "Exceeds frequency limit", "91": "Issuer or switch inoperative", "59": "Suspected fraud",
             "N7": "CVV2 failure", "1A": "Additional customer authentication required",
             "57": "Transaction not permitted to cardholder", "62": "Restricted card"}
DECLINE_POS = (["51", "05", "55", "54", "91", "57", "62"], [.45, .20, .13, .06, .06, .06, .04])
DECLINE_ECOM = (["51", "05", "N7", "1A", "54", "14", "91", "57"], [.33, .20, .10, .14, .08, .05, .05, .05])
DECLINE_ATM = (["51", "61", "55", "65", "05", "91"], [.35, .20, .20, .08, .10, .07])
DECLINE_FRAUD = (["59", "05", "N7", "1A", "14"], [.40, .25, .15, .15, .05])


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------
class Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def choice(self, seq, p=None):
        p = None if p is None else np.asarray(p, float) / np.sum(p)
        return seq[self.rng.choice(len(seq), p=p)]

    def digits(self, n: int) -> str:
        return "".join(self.rng.choice(list(string.digits), n))

    def letters(self, n: int) -> str:
        return "".join(self.rng.choice(list(string.ascii_uppercase), n))

    def alnum(self, n: int) -> str:
        return "".join(self.rng.choice(list(string.ascii_uppercase + string.digits), n))

    def u(self) -> float:
        return float(self.rng.random())

    def lognorm(self, mean: float, sigma: float) -> float:
        return float(self.rng.lognormal(np.log(mean), sigma))


def zipf_weights(n: int, a: float = 1.0) -> np.ndarray:
    w = 1.0 / np.arange(1, n + 1) ** a
    return w / w.sum()


def luhn_digit(num: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return str((10 - total % 10) % 10)


def sample_local_ts(g: Gen, start: str, end: str, profile: str, weekend_boost: float = 1.0) -> pd.Timestamp:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    days = (e - s).days + 1
    while True:
        d = s + pd.Timedelta(days=int(g.rng.integers(0, days)))
        if d.weekday() < 5 or g.u() < 0.75 * weekend_boost:
            break
    h = np.array(HOURS[profile], float)
    hour = int(g.rng.choice(24, p=h / h.sum()))
    return d + pd.Timedelta(hours=hour, minutes=int(g.rng.integers(0, 60)), seconds=int(g.rng.integers(0, 60)),
                            milliseconds=int(g.rng.integers(0, 1000)))


def to_utc(ts_local: pd.Timestamp, tz: str) -> pd.Timestamp:
    try:
        return ts_local.tz_localize(tz, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)
    except Exception:
        return ts_local


def from_utc(ts_utc: pd.Timestamp, tz: str) -> pd.Timestamp:
    return ts_utc.tz_localize("UTC").tz_convert(tz).tz_localize(None)


def busday(d: pd.Timestamp, n: int) -> pd.Timestamp:
    return pd.Timestamp(np.busday_offset(d.date(), n, roll="forward"))


def minor_exp(ccy: str) -> int:
    return 0 if ccy == "JPY" else 2


def round_ccy(x: float, ccy: str) -> float:
    return float(round(x)) if ccy == "JPY" else round(x, 2)


# --------------------------------------------------------------------------
# Population builders
# --------------------------------------------------------------------------
def make_bin(g: Gen, scheme: str) -> str:
    if scheme == "VISA":
        return "4" + g.digits(5)
    if scheme == "MC":
        return "5" + g.choice(list("12345")) + g.digits(4)
    if scheme == "AMEX":
        return g.choice(["34", "37"]) + g.digits(4)
    if scheme == "JCB":
        return "35" + g.digits(4)
    return "62" + g.digits(4)          # UnionPay


def make_card(g: Gen, cc: str, scheme: str, ctype: str, product: str, name: str, cust: str, acct: str,
              bins: dict, start: str) -> dict:
    key = (scheme, ctype, product)
    if key not in bins:
        bins[key] = make_bin(g, scheme)
    b6 = bins[key]
    pan_len = 15 if scheme == "AMEX" else 16
    last4 = g.digits(4)
    exp_year = int(g.rng.integers(2025, 2031))
    exp_month = int(g.rng.integers(1, 13))
    if exp_year == 2025 and exp_month < pd.Timestamp(start).month:
        exp_year = 2028
    return {"scheme": scheme, "card_type": ctype, "product": product, "bin6": b6, "bin8": b6 + g.digits(2),
            "last4": last4, "pan_len": pan_len, "masked": b6 + "*" * (pan_len - 10) + last4,
            "exp": f"{exp_year}-{exp_month:02d}", "issuer_cc": cc, "name": name, "cust": cust, "acct": acct,
            "abroad_p": g.choice([.02, .05, .1, .2], p=[.5, .3, .15, .05]),
            "ecom_p": g.choice([.12, .25, .4], p=[.35, .45, .2]),
            "activity": g.lognorm(1, 0.8), "compromised": False}


def merchant_name(g: Gen, mcc: str, cc: str) -> tuple[str, str | None]:
    """Returns (latin name, greek-script name or None)."""
    if cc == "GR" and mcc in GR_SHOP and g.u() < 0.6:
        noun, noun_gr = GR_SHOP[mcc]
        sur, sur_gr = g.choice(GR_SURNAMES)
        return f"{noun} {sur}", f"{noun_gr} {sur_gr}"
    if mcc == "6011":
        return f"{g.choice(CO_A)} Bank ATM", None
    return f"{g.choice(CO_A)} {g.choice(MCC_NOUN[mcc])}", None


def make_merchants(g: Gen, countries: dict, per_country: int, mcc_filter=None, acquirers=None) -> list[dict]:
    """countries: cc -> share of `per_country`; every (cc, mcc) bucket gets at least one merchant."""
    out = []
    mccs = [m for m in MCC if mcc_filter is None or m in mcc_filter]
    w = np.array([MCC[m][6] for m in mccs])
    for cc, share in countries.items():
        n = max(len(mccs), int(per_country * share))
        counts = np.maximum(1, np.round(w / w.sum() * n)).astype(int)
        for mcc, k in zip(mccs, counts):
            for _ in range(k):
                name, name_gr = merchant_name(g, mcc, cc)
                if cc == "US":
                    city, st, zp, tz = g.choice(US_CITIES)
                else:
                    city, st, zp, tz = g.choice(CITIES.get(cc, ["Capital"])), "", "", TZ[cc]
                online = MCC[mcc][4] >= 0.95 or g.u() < MCC[mcc][4] * 0.5
                legal = f"{name.split(' ')[0]} {g.choice(['Holdings', 'Group', 'Enterprises', 'Trading'])} " + \
                        {"GB": "Ltd", "IE": "Ltd", "US": "LLC", "GR": "S.A.", "CY": "Ltd"}.get(cc, "GmbH")
                out.append({"mid": g.digits(15), "name": name, "name_gr": name_gr, "legal_name": legal, "mcc": mcc,
                            "city": city, "state": st, "zip": zp, "country": cc, "ccy": CCY[cc], "tz": tz,
                            "online": online, "tids": [g.alnum(8) for _ in range(int(g.rng.integers(1, 4)))],
                            "acq": g.choice(acquirers) if acquirers else g.digits(6),
                            "store": f"S{g.digits(4)}"})
    return out


def index_merchants(merchants: list[dict]) -> dict:
    idx = {}
    for m in merchants:
        idx.setdefault((m["country"], m["mcc"]), []).append(m)
    return idx


def pick_entry(g: Gen, region: str, amount_eur: float, channel: str, mcc: str, recurring: bool) -> tuple[str, str]:
    """Returns (entry mode, wallet)."""
    if channel == "ECOM":
        if recurring:
            return "COF", ""
        return "ECOM", (g.choice(["APPLE_PAY", "GOOGLE_PAY"], p=[.6, .4]) if g.u() < 0.14 else "")
    if channel == "MOTO":
        return "MANUAL", ""
    if channel == "ATM":
        return "CHIP", ""
    cl, chip, mag = (.45, .48, .06) if region == "US" else (.72, .26, .01)
    limit = {"EU": 50, "UK": 100, "US": 10_000}[region]
    mode = g.choice(["CONTACTLESS", "CHIP", "MAGSTRIPE", "MANUAL"], p=[cl, chip, mag, .01])
    wallet = ""
    if mode == "CONTACTLESS":
        if g.u() < (0.30 if region == "EU" else 0.42):
            wallet = g.choice(["APPLE_PAY", "GOOGLE_PAY", "SAMSUNG_PAY"], p=[.55, .40, .05])
        elif amount_eur > limit:
            mode = "CHIP"
    return mode, wallet


def ecom_security(g: Gen, region: str, scheme: str, amount_eur: float, recurring: bool, fraud: bool) -> dict:
    eci_map = {"MC": ("02", "01", "00")}
    full, attempt, none = eci_map.get(scheme, ("05", "06", "07"))
    exemption, version, eci = "", "", none
    if recurring:
        exemption = "MIT"
    elif region in ("EU", "UK"):
        if amount_eur < 30 and g.u() < 0.35:
            exemption = "LVP"
        elif g.u() < 0.12:
            exemption = "TRA"
        else:
            version = g.choice(["2.2.0", "2.1.0", "1.0.2"], p=[.72, .25, .03])
            eci = full if g.u() < (0.92 if not fraud else 0.55) else attempt
    else:  # US: 3DS rarely used
        if g.u() < 0.15:
            version = g.choice(["2.2.0", "2.1.0"], p=[.7, .3])
            eci = full if g.u() < 0.85 else attempt
    cvv = "" if recurring else g.choice(["M", "N", "P", "U"], p=([.75, .18, .02, .05] if fraud else [.94, .015, .01, .035]))
    avs = "" if region == "EU" or recurring else g.choice(["Y", "Z", "A", "N", "U"],
                                                         p=([.35, .15, .1, .3, .1] if fraud else [.7, .1, .08, .05, .07]))
    return {"eci": eci, "three_ds_version": version, "sca_exemption": exemption, "cvv_result": cvv,
            "avs_result": avs, "liability_shift": eci in (full, attempt) and version != ""}


def simulate(g: Gen, cards: list[dict], midx: dict, n: int, start: str, end: str, region: str, home_cc: str,
             abroad: dict, ecom_foreign: dict, fraud_card_share: float, decline_base: float) -> list[dict]:
    """Core card-transaction simulator (issuer view: all authorisations incl. declines)."""
    weights = np.array([c["activity"] for c in cards])
    weights /= weights.sum()
    mccs = list(MCC)
    ab_cc, ab_p = list(abroad), np.array(list(abroad.values()), float)
    ef_cc, ef_p = list(ecom_foreign), np.array(list(ecom_foreign.values()), float)

    def merchant_for(cc: str, mcc: str):
        lst = midx.get((cc, mcc)) or midx.get((home_cc, mcc))
        return lst[g.rng.choice(len(lst), p=zipf_weights(len(lst), 0.8))]

    def amount_eur(mcc: str) -> float:
        base, sig = MCC[mcc][2], MCC[mcc][3]
        if mcc == "6011":
            return float(g.choice([20, 40, 50, 60, 100, 150, 200, 300], p=[.12, .1, .2, .08, .25, .08, .12, .05]))
        if mcc == "4111":
            return float(g.choice([1.2, 1.5, 2.1, 2.8, 3.5, 4.0, 14.0]))
        return g.lognorm(base, sig)

    recs = []
    n_fraud_cards = int(len(cards) * fraud_card_share)
    fraud_cards = set(g.rng.choice(len(cards), size=n_fraud_cards, replace=False).tolist())
    fraud_rows = []
    for ci in fraud_cards:
        c = cards[ci]
        c["compromised"] = True
        t0 = sample_local_ts(g, start, end, "fraud")
        burst = int(g.rng.integers(2, 9))
        foreign = g.choice(["US", "GB", "NL", "HK", "TR", "MX"] if region != "US" else ["GB", "NL", "HK", "MX", "CA", "US"])
        testing = g.u() < 0.4
        for k in range(burst):
            t = t0 + pd.Timedelta(minutes=float(g.rng.exponential(90)) * (k + 1))
            r = g.u()
            if r < 0.75:
                ch, mcc = "ECOM", g.choice(["5732", "5816", "4829", "5944", "5999", "4511", "5734", "5815"],
                                           p=[.25, .15, .12, .08, .15, .1, .08, .07])
            elif r < 0.9:
                ch, mcc = "POS", g.choice(["5732", "5944", "5411", "5541", "5311"])
            else:
                ch, mcc = "ATM", "6011"
            cc = foreign if (ch != "ECOM" or g.u() < 0.6) else home_cc
            amt = 1.0 if (testing and k < 2) else amount_eur(mcc) * g.choice([1, 1.5, 2.5, 4])
            if testing and k < 2:
                ch, mcc = "ECOM", g.choice(["5816", "5999", "5815"])
            fraud_rows.append((ci, t, ch, mcc, cc, amt))

    n_normal = n - len(fraud_rows)
    card_idx = g.rng.choice(len(cards), size=n_normal, p=weights)
    for ci in card_idx:
        c = cards[ci]
        ch = "ECOM" if g.u() < c["ecom_p"] else "POS"
        w = np.array([MCC[m][6] * (MCC[m][4] if ch == "ECOM" else (1 - MCC[m][4])) for m in mccs]) + 1e-9
        mcc = mccs[g.rng.choice(len(mccs), p=w / w.sum())]
        if mcc == "6011":
            ch = "ATM"
        if ch == "POS" and mcc in ("7011", "4511", "7512", "4121") and g.u() < 0.04:
            ch = "MOTO"
        if ch == "ECOM":
            cc = home_cc if g.u() > 0.3 else ef_cc[g.rng.choice(len(ef_cc), p=ef_p / ef_p.sum())]
        else:
            cc = home_cc if g.u() > c["abroad_p"] else ab_cc[g.rng.choice(len(ab_cc), p=ab_p / ab_p.sum())]
        t = sample_local_ts(g, start, end, MCC[mcc][7] if ch != "ECOM" else "online",
                            weekend_boost=1.3 if MCC[mcc][1] in ("Dining", "Entertainment") else 1.0)
        recs.append(_txn(g, c, merchant_for(cc, mcc), t, ch, amount_eur(mcc), region, False, decline_base))
    for ci, t, ch, mcc, cc, amt in fraud_rows:
        recs.append(_txn(g, cards[ci], merchant_for(cc, mcc), t, ch, amt, region, True, decline_base))
    return recs


def _txn(g: Gen, c: dict, m: dict, t_local: pd.Timestamp, ch: str, amt_eur: float, region: str, fraud: bool,
         decline_base: float) -> dict:
    mcc = m["mcc"]
    recurring = ch == "ECOM" and not fraud and g.u() < MCC[mcc][5]
    if recurring and mcc in ("4899", "7997", "4814", "4900", "5815"):
        t_local = t_local.normalize() + pd.Timedelta(hours=int(g.rng.integers(0, 6)), minutes=int(g.rng.integers(0, 60)))
        amt_eur = MCC[mcc][2] * g.choice([0.75, 1.0, 1.0, 1.25, 1.5])
    ccy = m["ccy"]
    amount = round_ccy(amt_eur * USD_PER["EUR"] / USD_PER[ccy], ccy)
    if mcc == "6011":
        amount = round_ccy(max(20.0, round(amount / 20) * 20), ccy)
    entry, wallet = pick_entry(g, region, amt_eur, ch, mcc, recurring)
    if fraud and ch == "POS":
        entry, wallet = ("MAGSTRIPE" if g.u() < 0.6 else "MANUAL"), ""
    sec = ecom_security(g, region, c["scheme"], amt_eur, recurring, fraud) if ch == "ECOM" else \
        {"eci": "", "three_ds_version": "", "sca_exemption": "", "cvv_result": "", "avs_result": "", "liability_shift": False}
    if fraud:
        approved = g.u() > 0.4
        resp = "00" if approved else g.choice(*DECLINE_FRAUD)
        risk = int(g.rng.uniform(550, 999)) if g.u() < 0.75 else int(min(999, g.rng.gamma(2, 150)))
    else:
        p_dec = decline_base * (2.0 if c["card_type"] == "PREPAID" else 1.0) * (1.6 if ch == "ECOM" else 1.0)
        if g.u() < p_dec:
            dec = DECLINE_ATM if ch == "ATM" else DECLINE_ECOM if ch == "ECOM" else DECLINE_POS
            resp = g.choice(*dec)
            if resp == "1A" and region == "US":
                resp = "05"
            if resp == "55" and entry not in ("CHIP",):
                resp = "51"
        else:
            resp = "00"
        risk = int(min(999, g.rng.gamma(2, 55)))
    if resp == "N7" and sec["cvv_result"] == "M":
        sec["cvv_result"] = "N"
    return {"card": c, "m": m, "t_local": t_local, "t_utc": to_utc(t_local, m["tz"]), "channel": ch,
            "amount": amount, "currency": ccy, "amount_eur": amt_eur, "entry": entry, "wallet": wallet,
            "recurring": recurring, "fraud": fraud, "resp": resp, "risk": risk, **sec}


# --------------------------------------------------------------------------
# Noise engine + ground-truth writer
# --------------------------------------------------------------------------
NA_TOKENS = {"", "N/A", "NULL", "null", "n/a", "-", "NONE", "?", " ", "None", "nan"}


class Noise:
    def __init__(self, g: Gen, df: pd.DataFrame):
        self.g = g
        self.df = df
        self.log: list[dict] = []

    def _rows(self, col, rate, mask=None):
        s = self.df[col]
        ok = s.notna() & ~s.astype(str).isin(NA_TOKENS)
        if mask is not None:
            ok &= np.asarray(mask, bool)
        idx = self.df.index[ok.values]
        k = self.g.rng.binomial(len(idx), rate)
        return self.g.rng.choice(idx, size=k, replace=False) if k else []

    def apply(self, col, rate, fn, issue, mask=None):
        for i in self._rows(col, rate, mask):
            old = self.df.at[i, col]
            try:
                new = fn(old)
            except (ValueError, IndexError):
                continue
            if new != old:
                self.df.at[i, col] = new
                self.log.append({"_rid": self.df.at[i, "_rid"], "field": col, "issue": issue,
                                 "original_value": old, "noisy_value": new})

    def missing(self, col, rate, tokens=("",), mask=None, issue="missing_value"):
        self.apply(col, rate, lambda v: self.g.choice(list(tokens)), issue, mask)

    def whitespace(self, col, rate):
        self.apply(col, rate, lambda v: (" " + v) if self.g.u() < .4 else (v + self.g.choice([" ", "   "])),
                   "leading_trailing_whitespace")

    def case(self, col, rate):
        self.apply(col, rate, lambda v: v.upper() if (self.g.u() < .5 and v != v.upper()) else v.lower(),
                   "inconsistent_case")

    def mojibake(self, col, rate, src_enc="utf-8", issue="encoding_mojibake"):
        nonascii = self.df[col].astype(str).map(lambda s: not s.isascii())
        self.apply(col, rate, lambda v: v.encode(src_enc).decode("latin-1", errors="replace"), issue, nonascii)

    def typo(self, col, rate):
        def f(v):
            if len(v) < 5:
                return v
            i = int(self.g.rng.integers(1, len(v) - 2))
            op = self.g.choice(["swap", "drop", "dup"])
            return (v[:i] + v[i + 1] + v[i] + v[i + 2:]) if op == "swap" else \
                (v[:i] + v[i + 1:]) if op == "drop" else (v[:i] + v[i] + v[i:])
        self.apply(col, rate, f, "typo")

    def variants(self, col, rate, mapping: dict, issue="inconsistent_category_label"):
        self.apply(col, rate, lambda v: self.g.choice(mapping[v]) if v in mapping else v, issue)

    def custom(self, col, rate, fn, issue, mask=None):
        self.apply(col, rate, fn, issue, mask)

    def note(self, rid, col, issue, old, new):
        self.log.append({"_rid": rid, "field": col, "issue": issue, "original_value": old, "noisy_value": new})


def add_exact_duplicates(g: Gen, df: pd.DataFrame, rate: float, log: list, issue="exact_duplicate_row") -> pd.DataFrame:
    k = int(len(df) * rate)
    src = set(g.rng.choice(len(df), size=k, replace=False).tolist())
    rows = []
    for pos, r in enumerate(df.to_dict("records")):
        rows.append(r)
        if pos in src:
            d = dict(r)
            d["_rid"] = f"{r['_rid']}_dup"
            rows.append(d)
            log.append({"_rid": d["_rid"], "field": "*", "issue": issue, "original_value": r["transaction_id"],
                        "noisy_value": r["transaction_id"]})
    return pd.DataFrame(rows)


def to_str_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.astype(object).where(df.notna(), "")
    return out.map(lambda v: "" if v is None else v)


def finalize(name: str, clean: pd.DataFrame, dirty: pd.DataFrame, log: list, colmap: dict, notes: dict,
             csv_kwargs: dict, description: str, extra_clean_cols=("_true_fraud",)):
    """`dirty` has one column per SOURCE column (already renamed) plus `_rid` and `transaction_id`."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)
    dirty = dirty.reset_index(drop=True)
    rid_rows: dict = {}
    for pos, rid in enumerate(dirty["_rid"]):
        rid_rows.setdefault(rid, []).append(pos)
    rows = []
    for e in log:
        f = e["field"]
        src, canon = ("*", "*") if f == "*" else (f, colmap.get(f) or "")
        for pos in rid_rows.get(e["_rid"], []):
            rows.append({"row_number": pos + 2, "transaction_id": dirty.at[pos, "transaction_id"],
                         "source_column": src, "canonical_field": canon, "issue": e["issue"],
                         "original_value": e["original_value"], "noisy_value": e["noisy_value"]})
    nlog = pd.DataFrame(rows).sort_values(["row_number", "source_column"]).reset_index(drop=True)

    out = dirty[list(colmap)]
    out.to_csv(DATA_DIR / f"{name}.csv", index=False, **csv_kwargs)
    clean = clean.copy()
    for c in clean.columns:
        if pd.api.types.is_datetime64_any_dtype(clean[c]):
            clean[c] = clean[c].dt.floor("ms")
    cols = [c for c in CANONICAL if c in clean.columns] + [c for c in extra_clean_cols if c in clean.columns]
    clean[cols].to_csv(GT_DIR / f"{name}_clean.csv", index=False)
    nlog.to_csv(GT_DIR / f"{name}_noise_log.csv", index=False)
    mapping = {
        "dataset": f"data/{name}.csv", "description": description, "file_format": csv_kwargs,
        "rows": len(out), "unique_records": len(clean),
        "columns": [{"source_column": c, "canonical_field": colmap[c], **({"note": notes[c]} if c in notes else {})}
                    for c in colmap],
        "canonical_fields_not_present": [f for f in CANONICAL if f not in colmap.values()],
    }
    (GT_DIR / f"{name}_column_mapping.json").write_text(json.dumps(mapping, indent=2, ensure_ascii=False))
    print(f"{name}: {len(out):,} rows x {len(out.columns)} cols, {len(nlog):,} injected issues")


# --------------------------------------------------------------------------
# ds4 - Greek issuer authorisation log (ISO 8583 style)
# --------------------------------------------------------------------------
def build_ds4(g: Gen):
    start, end = "2025-03-01", "2025-03-31"      # includes the EU DST switch on 30 March
    bins: dict = {}
    cards = []
    for k in range(1100):
        first, (sur, _) = g.choice(GR_FIRST), g.choice(GR_SURNAMES)
        scheme = g.choice(["VISA", "MC"], p=[.62, .38])
        ctype = g.choice(["DEBIT", "CREDIT", "PREPAID"], p=[.58, .37, .05])
        product = g.choice(["CLASSIC", "GOLD", "PLATINUM", "BUSINESS"], p=[.55, .25, .1, .1]) if ctype != "PREPAID" else "CLASSIC"
        cust = f"GRC{g.digits(8)}"
        cards.append(make_card(g, "GR", scheme, ctype, product, f"{first} {sur}".upper(), cust,
                               f"GR{g.digits(14)}", bins, start))
    acquirers = [g.digits(6) for _ in range(14)]
    merchants = make_merchants(g, {"GR": 1.0, "CY": .08, "DE": .08, "IT": .08, "FR": .06, "ES": .05, "GB": .08,
                                   "NL": .05, "IE": .05, "US": .08, "TR": .04, "BG": .04, "HK": .03, "MX": .03},
                               per_country=900, acquirers=acquirers)
    midx = index_merchants(merchants)
    base = simulate(g, cards, midx, 9_800, start, end, "EU", "GR",
                    abroad={"CY": 3, "IT": 2, "DE": 2, "FR": 1.5, "ES": 1, "GB": 1.5, "BG": 1, "TR": 1, "NL": 1},
                    ecom_foreign={"IE": 4, "NL": 3, "GB": 2, "US": 3, "DE": 1},
                    fraud_card_share=0.022, decline_base=0.05)

    recs = []
    stan = 100000
    for i, r in enumerate(sorted(base, key=lambda x: x["t_utc"])):
        c, m = r["card"], r["m"]
        stan = stan + int(g.rng.integers(1, 40))
        stip = r["resp"] == "00" and g.u() < 0.006
        ttype = "CASH_WITHDRAWAL" if r["channel"] == "ATM" else "PURCHASE"
        if ttype == "PURCHASE" and r["channel"] == "POS" and g.u() < 0.012:
            ttype = "REFUND"
        mti = "0120" if stip else ("0200" if c["card_type"] != "CREDIT" and r["channel"] in ("POS", "ATM") else "0100")
        billing_ccy = "EUR"
        rate = 1.0 if r["currency"] == "EUR" else USD_PER[r["currency"]] / USD_PER["EUR"] * (1 + float(g.rng.normal(0.01, 0.003)))
        billing = round(r["amount"] * rate, 2)
        approved = r["resp"] == "00"
        reported = r["fraud"] and g.u() < 0.88
        friendly = (not r["fraud"]) and approved and g.u() < 0.0006
        t = r["t_utc"]
        recs.append({
            "_rid": f"r{i}", "transaction_id": f"AUTH{t:%Y%m%d}{i:06d}", "message_type": mti,
            "transaction_type": ttype, "transaction_timestamp": from_utc(t, "Europe/Athens"),
            "transaction_utc": t, "transaction_local_datetime": r["t_local"],
            "posting_date": busday(r["t_local"], 1) if approved else pd.NaT,
            "amount": r["amount"], "currency": r["currency"], "billing_amount": billing, "billing_currency": billing_ccy,
            "fx_rate": round(rate, 6) if r["currency"] != "EUR" else None,
            "card_pan_masked": c["masked"], "card_bin": c["bin6"], "card_last4": c["last4"], "card_expiry": c["exp"],
            "card_scheme": c["scheme"], "card_type": c["card_type"], "card_product": c["product"],
            "issuer_country": "GR", "cardholder_name": c["name"], "customer_id": c["cust"], "account_id": c["acct"],
            "merchant_id": m["mid"], "merchant_name": m["name_gr"] if (m["name_gr"] and g.u() < 0.08) else m["name"],
            "merchant_city": m["city"], "merchant_country": m["country"], "mcc": m["mcc"],
            "terminal_id": g.choice(m["tids"]), "acquirer_id": m["acq"], "channel": r["channel"],
            "pos_entry_mode": r["entry"], "card_present": r["channel"] in ("POS", "ATM"), "wallet_type": r["wallet"],
            "recurring_indicator": r["recurring"], "eci": r["eci"], "sca_exemption": r["sca_exemption"],
            "cvv_result": r["cvv_result"], "auth_code": g.alnum(6) if approved else "",
            "response_code": r["resp"], "response_status": "APPROVED" if approved else "DECLINED",
            "decline_reason": "" if approved else RESP_TEXT[r["resp"]],
            "rrn": f"{t.year % 10}{t.dayofyear:03d}{t.hour:02d}{g.digits(6)}", "stan": f"{stan % 1_000_000:06d}",
            "risk_score": None if stip else r["risk"],
            "fraud_flag": "CONFIRMED_FRAUD" if (reported or friendly) else "NO_FRAUD",
            "fraud_reported_date": (r["t_local"] + pd.Timedelta(days=int(g.rng.integers(1, 21)))).normalize()
            if (reported or friendly) else pd.NaT,
            "_true_fraud": int(r["fraud"]), "_stip": stip, "_unreported": r["fraud"] and not reported,
            "_friendly": friendly,
        })
    df = pd.DataFrame(recs)
    # reversals (0400) of ~1.4% of approved purchases
    rev_src = df[(df.response_code == "00") & (df.message_type != "0120")].sample(frac=0.014, random_state=4)
    revs = rev_src.copy()
    revs["_rid"] = revs["_rid"] + "_rev"
    revs["message_type"] = "0400"
    revs["transaction_type"] = "REVERSAL"
    revs["original_transaction_id"] = rev_src["transaction_id"].values
    revs["transaction_id"] = [f"REV{t:%Y%m%d}{g.digits(6)}" for t in revs["transaction_utc"]]
    lag = pd.to_timedelta(g.rng.integers(5, 3600, len(revs)), unit="s")
    for c in ("transaction_timestamp", "transaction_utc", "transaction_local_datetime"):
        revs[c] = revs[c] + lag
    revs["stan"] = [g.digits(6) for _ in range(len(revs))]
    revs["posting_date"] = pd.NaT
    revs["_true_fraud"] = 0
    revs["fraud_flag"] = "NO_FRAUD"
    revs["fraud_reported_date"] = pd.NaT
    df["original_transaction_id"] = ""
    clean = pd.concat([df, revs], ignore_index=True).sort_values("transaction_utc").reset_index(drop=True)

    # ---------- native ISO 8583-style rendering ----------
    n = clean
    exp = n["currency"].map(minor_exp)
    native = pd.DataFrame({
        "_rid": n["_rid"], "transaction_id": n["transaction_id"],
        "LOG_TS": n["transaction_timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3],
        "MTI": n["message_type"],
        "DE002_PAN": n["card_pan_masked"],
        "DE003_PROC_CODE": n["transaction_type"].map({"PURCHASE": "000000", "CASH_WITHDRAWAL": "010000",
                                                      "REFUND": "200000"}).fillna("000000"),
        "DE004_AMT_TXN": [f"{int(round(a * 10 ** e)):012d}" for a, e in zip(n["amount"], exp)],
        "DE006_AMT_CARDHOLDER_BILL": [f"{int(round(a * 100)):012d}" for a in n["billing_amount"]],
        "DE007_TRANSMISSION_DTTM": n["transaction_utc"].dt.strftime("%m%d%H%M%S"),
        "DE010_CONV_RATE_CH_BILL": [("" if pd.isna(r) else f"6{int(round(r * 1e6)):07d}"[-8:]) for r in n["fx_rate"]],
        "DE011_STAN": n["stan"],
        "DE012_LOCAL_TIME": n["transaction_local_datetime"].dt.strftime("%H%M%S"),
        "DE013_LOCAL_DATE": n["transaction_local_datetime"].dt.strftime("%m%d"),
        "DE014_EXP_DATE": n["card_expiry"].map(lambda s: s[2:4] + s[5:7]),
        "DE015_SETTLE_DATE": n["posting_date"].dt.strftime("%m%d").fillna(""),
        "DE018_MCC": n["mcc"],
        "DE022_POS_ENTRY_MODE": n["pos_entry_mode"].map({"CHIP": "051", "CONTACTLESS": "071", "MAGSTRIPE": "901",
                                                         "ECOM": "812", "MANUAL": "012", "COF": "102"}),
        "DE032_ACQ_INST_ID": n["acquirer_id"],
        "DE037_RRN": n["rrn"],
        "DE038_AUTH_ID_RESP": n["auth_code"],
        "DE039_RESP_CODE": n["response_code"],
        "DE041_CARD_ACCEPTOR_TID": n["terminal_id"],
        "DE042_CARD_ACCEPTOR_ID": n["merchant_id"],
        "DE043_CARD_ACCEPTOR_NAME_LOC": [f"{nm[:25]:<25}{ct[:13]:<13}{(cc if sch == 'VISA' else '')}"
                                         f"{'' if sch == 'VISA' else ISO3[cc]}"[:40]
                                         for nm, ct, cc, sch in zip(n["merchant_name"], n["merchant_city"],
                                                                    n["merchant_country"], n["card_scheme"])],
        "DE049_CCY_CODE_TXN": n["currency"].map(CCY_NUM),
        "DE051_CCY_CODE_CH_BILL": n["billing_currency"].map(CCY_NUM),
        "DE090_ORIG_DATA_ELEMENTS": n["original_transaction_id"],
        "NETWORK": n["card_scheme"].map({"VISA": "VIS", "MC": "MCI"}),
        "CARD_FUNDING": n["card_type"].str[0],
        "CARD_PRODUCT_CD": [{"VISA": "V", "MC": "M"}[s] + {"CLASSIC": "CL", "GOLD": "GD", "PLATINUM": "PL",
                                                           "BUSINESS": "BS"}[p] for s, p in zip(n["card_scheme"], n["card_product"])],
        "CUST_ID": n["customer_id"], "CARD_ACCT_ID": n["account_id"],
        "CHANNEL_IND": n["channel"],
        "TOKEN_REQUESTOR": n["wallet_type"],
        "ECI": n["eci"], "SCA_EXEMPTION": n["sca_exemption"], "CVV2_RSLT": n["cvv_result"],
        "RECURRING_IND": n["recurring_indicator"].map({True: "Y", False: "N"}),
        "RISK_SCORE": n["risk_score"].map(lambda v: "" if pd.isna(v) else str(int(v))),
        "STIP_IND": n["_stip"].map({True: "Y", False: "N"}),
        "FRAUD_STATUS": n["fraud_flag"],
        "FRAUD_RPT_DT": n["fraud_reported_date"].dt.strftime("%Y-%m-%d").fillna(""),
        "HOST_NODE": [g.choice(["ATH-AUTH-01", "ATH-AUTH-02", "THE-AUTH-DR"], p=[.49, .49, .02]) for _ in range(len(n))],
        "SRC_FILE_SEQ": [f"{zlib.crc32(str(t)[:10].encode()) % 9000 + 1000}" for t in n["transaction_utc"]],
    })
    nz = Noise(g, to_str_frame(native))
    # label noise is part of the generated truth: log it explicitly
    for _, r in n[n["_unreported"] == True].iterrows():  # noqa: E712
        nz.note(r["_rid"], "FRAUD_STATUS", "label_noise_unreported_fraud", "CONFIRMED_FRAUD", "NO_FRAUD")
    for _, r in n[n["_friendly"] == True].iterrows():  # noqa: E712
        nz.note(r["_rid"], "FRAUD_STATUS", "label_noise_friendly_fraud_claim", "NO_FRAUD", "CONFIRMED_FRAUD")
    NA = ("", " ", "NULL")
    nz.missing("RISK_SCORE", 0.02, NA)
    nz.missing("CUST_ID", 0.004, NA)
    nz.missing("DE032_ACQ_INST_ID", 0.003, NA)
    nz.missing("TOKEN_REQUESTOR", 0.05, NA)
    nz.missing("DE041_CARD_ACCEPTOR_TID", 0.004, NA)
    nz.missing("DE038_AUTH_ID_RESP", 0.006, NA, mask=native["DE039_RESP_CODE"] == "00",
               issue="missing_auth_code_on_approval")
    nz.missing("DE012_LOCAL_TIME", 0.004, NA)
    nz.custom("DE004_AMT_TXN", 0.03, lambda v: v.lstrip("0") or "0", "leading_zeros_stripped")
    nz.custom("DE004_AMT_TXN", 0.008, lambda v: f"{int(v) / 100:.2f}", "amount_in_major_units_not_minor")
    nz.custom("DE006_AMT_CARDHOLDER_BILL", 0.02, lambda v: v.lstrip("0") or "0", "leading_zeros_stripped")
    nz.custom("DE039_RESP_CODE", 0.03, lambda v: str(int(v)) if v.isdigit() else v, "leading_zeros_stripped")
    nz.custom("DE018_MCC", 0.6, lambda v: v.lstrip("0"), "leading_zeros_stripped", native["DE018_MCC"] == "0742")
    nz.custom("DE018_MCC", 0.004, lambda v: g.choice(["0000", "9999"]), "invalid_mcc")
    nz.custom("ECI", 0.04, lambda v: v.lstrip("0") or "0", "leading_zeros_stripped")
    nz.custom("DE043_CARD_ACCEPTOR_NAME_LOC", 0.03, lambda v: " ".join(v.split()), "fixed_width_padding_collapsed")
    nz.custom("DE043_CARD_ACCEPTOR_NAME_LOC", 0.35, lambda v: v.encode("cp1253", errors="replace").decode("latin-1"),
              "encoding_greek_cp1253_read_as_latin1", native["DE043_CARD_ACCEPTOR_NAME_LOC"].map(lambda s: not s.isascii()))
    nz.custom("DE049_CCY_CODE_TXN", 0.01, lambda v: {n_: a for a, n_ in CCY_NUM.items()}.get(v, v),
              "alpha_currency_in_numeric_field")
    nz.custom("DE002_PAN", 0.04, lambda v: g.choice([v.replace("*", "X"), v[-4:].rjust(len(v), "*"),
                                                     f"{v[:4]} {v[4:8]} {v[8:12]} {v[12:]}"]), "masking_format_inconsistent")
    nz.custom("DE014_EXP_DATE", 0.012, lambda v: v[2:] + v[:2], "expiry_yymm_mmyy_swapped")
    nz.custom("LOG_TS", 0.02, lambda v: pd.Timestamp(v).tz_localize("Europe/Athens", ambiguous=True,
                                                                         nonexistent="shift_forward").isoformat(timespec="milliseconds"),
              "timestamp_with_offset_mixed")
    nz.custom("LOG_TS", 0.006, lambda v: pd.Timestamp(v).tz_localize("Europe/Athens", ambiguous=True,
                                                                          nonexistent="shift_forward").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
              "timestamp_utc_instead_of_local")
    nz.variants("NETWORK", 0.03, {"VIS": ["VISA", "Visa", "V"], "MCI": ["MC", "MASTERCARD", "M"]})
    nz.variants("CHANNEL_IND", 0.02, {"ECOM": ["E-COM", "CNP", "ecom"], "POS": ["CP", "pos"], "ATM": ["atm"]})
    nz.case("CVV2_RSLT", 0.01)
    nz.custom("CUST_ID", 0.02, lambda v: v[3:], "id_prefix_dropped")
    nz.custom("DE043_CARD_ACCEPTOR_NAME_LOC", 0.001, lambda v: f"{'TEST MERCHANT DO NOT USE':<25}{'ATHENS':<13}GR",
              "test_record_marker")
    log: list = []
    dirty = add_exact_duplicates(g, nz.df, 0.005, log)
    log += nz.log

    colmap = {
        "LOG_TS": "transaction_timestamp", "MTI": "message_type", "DE002_PAN": "card_pan_masked",
        "DE003_PROC_CODE": "transaction_type", "DE004_AMT_TXN": "amount", "DE006_AMT_CARDHOLDER_BILL": "billing_amount",
        "DE007_TRANSMISSION_DTTM": "transaction_timestamp", "DE010_CONV_RATE_CH_BILL": "fx_rate", "DE011_STAN": "stan",
        "DE012_LOCAL_TIME": "transaction_local_datetime", "DE013_LOCAL_DATE": "transaction_local_datetime",
        "DE014_EXP_DATE": "card_expiry", "DE015_SETTLE_DATE": "posting_date", "DE018_MCC": "mcc",
        "DE022_POS_ENTRY_MODE": "pos_entry_mode", "DE032_ACQ_INST_ID": "acquirer_id", "DE037_RRN": "rrn",
        "DE038_AUTH_ID_RESP": "auth_code", "DE039_RESP_CODE": "response_code", "DE041_CARD_ACCEPTOR_TID": "terminal_id",
        "DE042_CARD_ACCEPTOR_ID": "merchant_id", "DE043_CARD_ACCEPTOR_NAME_LOC": "merchant_name_location",
        "DE049_CCY_CODE_TXN": "currency", "DE051_CCY_CODE_CH_BILL": "billing_currency",
        "DE090_ORIG_DATA_ELEMENTS": "original_transaction_id", "NETWORK": "card_scheme", "CARD_FUNDING": "card_type",
        "CARD_PRODUCT_CD": "card_product", "CUST_ID": "customer_id", "CARD_ACCT_ID": "account_id",
        "CHANNEL_IND": "channel", "TOKEN_REQUESTOR": "wallet_type", "ECI": "eci", "SCA_EXEMPTION": "sca_exemption",
        "CVV2_RSLT": "cvv_result", "RECURRING_IND": "recurring_indicator", "RISK_SCORE": "risk_score",
        "STIP_IND": None, "FRAUD_STATUS": "fraud_flag", "FRAUD_RPT_DT": "fraud_reported_date",
        "HOST_NODE": None, "SRC_FILE_SEQ": None,
    }
    notes = {
        "LOG_TS": "Issuer host time, Europe/Athens local, no offset (DST switch on 2025-03-30)",
        "DE003_PROC_CODE": "ISO 8583 processing code: 000000 purchase, 010000 cash, 200000 refund",
        "DE004_AMT_TXN": "Minor units, zero-padded to 12 digits; exponent depends on DE049 (JPY = 0 decimals)",
        "DE006_AMT_CARDHOLDER_BILL": "Minor units (EUR cents), zero-padded",
        "DE007_TRANSMISSION_DTTM": "UTC, MMDDhhmmss (no year)",
        "DE010_CONV_RATE_CH_BILL": "ISO 8583 format: first digit = number of decimal places, then 7 digits; blank if same currency",
        "DE012_LOCAL_TIME": "Merchant local time hhmmss", "DE013_LOCAL_DATE": "Merchant local date MMDD (no year)",
        "DE014_EXP_DATE": "YYMM", "DE015_SETTLE_DATE": "MMDD; blank for declines and reversals",
        "DE022_POS_ENTRY_MODE": "051 chip, 071 contactless, 901 magstripe, 812 e-commerce, 012 keyed, 102 card-on-file",
        "DE043_CARD_ACCEPTOR_NAME_LOC": "Fixed width 40: name(25) city(13) country (ISO alpha-2 for Visa, alpha-3 for Mastercard)",
        "DE049_CCY_CODE_TXN": "ISO 4217 numeric", "DE051_CCY_CODE_CH_BILL": "ISO 4217 numeric",
        "DE090_ORIG_DATA_ELEMENTS": "Original transaction for 0400 reversals",
        "MTI": "0100 authorisation, 0200 financial (debit single message), 0120 stand-in advice, 0400 reversal",
        "CARD_FUNDING": "D debit, C credit, P prepaid",
        "CARD_PRODUCT_CD": "V/M + CL classic, GD gold, PL platinum, BS business",
        "FRAUD_STATUS": "Confirmed fraud (cardholder-reported). Contains label noise: see noise log",
        "STIP_IND": "Stand-in processing indicator - no canonical field",
        "HOST_NODE": "Processing node - not a payment attribute", "SRC_FILE_SEQ": "ETL lineage - not a payment attribute",
    }
    finalize("ds4_hellas_issuer_card_authorisations", clean, dirty, log, colmap, notes, {"sep": "|"},
             "Hellas Mutual Bank (GR card issuer) - one month of card authorisation messages incl. declines, "
             "reversals, stand-in advices and confirmed-fraud labels; ISO 8583 data-element naming")


# --------------------------------------------------------------------------
# ds5 - UK acquirer / PSP merchant export
# --------------------------------------------------------------------------
def build_ds5(g: Gen):
    start, end = "2025-09-01", "2025-11-30"
    retail_mccs = ["5411", "5812", "5814", "5813", "5541", "5912", "5651", "5732", "5999", "5977", "5942",
                   "4121", "7011", "7512", "5816", "5734", "4899", "7997", "0742", "7832", "5462"]
    merchants = make_merchants(g, {"GB": 1.0, "IE": 0.12}, per_country=170, mcc_filter=retail_mccs)
    for m in merchants:
        m["delayed_capture"] = m["mcc"] in ("7011", "7512") or (m["online"] and g.u() < 0.3)
    mw = zipf_weights(len(merchants), 0.7)
    order = g.rng.permutation(len(merchants))
    bins: dict = {}
    iss = {"GB": .78, "IE": .05, "DE": .02, "FR": .02, "ES": .015, "IT": .015, "NL": .01, "US": .05, "CA": .01,
           "AE": .01, "HK": .005, "SG": .005, "CH": .01, "PL": .01, "JP": .01}
    cards = []
    for k in range(7000):
        cc = g.choice(list(iss), p=list(iss.values()))
        scheme = g.choice(["VISA", "MC", "AMEX", "JCB", "UNIONPAY"],
                          p=[.56, .36, .06, .01, .01] if cc not in ("JP", "HK", "SG") else [.4, .3, .05, .15, .1])
        ctype = g.choice(["DEBIT", "CREDIT", "PREPAID"], p=[.62, .34, .04]) if scheme in ("VISA", "MC") else "CREDIT"
        cat = g.choice(["CONSUMER", "PREMIUM", "COMMERCIAL"], p=[.8, .12, .08])
        cards.append(make_card(g, cc, scheme, ctype, cat, "", "", "", bins, start) | {"cat": cat})

    recs = []
    i = 0
    cw = zipf_weights(len(cards), 0.5)
    for _ in range(9_000):
        m = merchants[order[g.rng.choice(len(merchants), p=mw)]]
        c = cards[g.rng.choice(len(cards), p=cw)]
        ch = "ECOM" if (m["online"] and (MCC[m["mcc"]][4] >= .95 or g.u() < .6)) else "POS"
        if ch == "POS" and m["mcc"] in ("7011", "7512", "4121") and g.u() < 0.05:
            ch = "MOTO"
        fraud = ch == "ECOM" and c["issuer_cc"] != "GB" and g.u() < 0.08 or (ch == "ECOM" and g.u() < 0.01)
        t = sample_local_ts(g, start, end, MCC[m["mcc"]][7] if ch == "POS" else "online")
        amt_eur = g.lognorm(MCC[m["mcc"]][2], MCC[m["mcc"]][3]) * (2 if fraud else 1)
        r = _txn(g, c, m, t, ch, amt_eur, "UK", fraud, decline_base=0.045)
        recs.append(r)
    recs.sort(key=lambda r: r["t_utc"])

    refusal_text = {"51": "Not enough balance", "05": "Refused", "54": "Expired Card", "55": "Invalid PIN",
                    "N7": "CVC Declined", "1A": "Authentication required", "14": "Invalid Card Number",
                    "91": "Issuer Unavailable", "57": "Transaction Not Permitted", "62": "Restricted Card",
                    "59": "FRAUD", "61": "Withdrawal amount exceeded", "65": "Withdrawal count exceeded"}
    rows = []
    seq = 0

    def psp_ref():
        nonlocal seq
        seq += 1
        return f"{g.digits(4)}{seq:012d}"

    def fees(amount, card, ch, settled_ccy_amount):
        domestic = card["issuer_cc"] in ("GB",) or (card["issuer_cc"] == "IE")
        if card["scheme"] in ("AMEX", "JCB", "UNIONPAY"):
            ic = None
            mk = round(settled_ccy_amount * 0.024 + 0.05, 2)
        else:
            if card["cat"] == "COMMERCIAL":
                pct = 0.018
            elif domestic:
                pct = 0.002 if card["card_type"] == "DEBIT" else 0.003
            else:
                pct = 0.015 if ch in ("ECOM", "MOTO") else 0.0115
            ic = round(settled_ccy_amount * pct, 4)
            mk = round(settled_ccy_amount * 0.0025 + (0.10 if ch == "ECOM" else 0.03), 2)
        sf = round(settled_ccy_amount * 0.0008 + 0.01, 4)
        return ic, sf, mk

    for r in recs:
        c, m = r["card"], r["m"]
        approved = r["resp"] == "00"
        base = {
            "card_bin": c["bin6"], "card_last4": c["last4"], "card_expiry": c["exp"], "card_scheme": c["scheme"],
            "card_type": c["card_type"], "card_product": c["cat"], "issuer_country": c["issuer_cc"],
            "merchant_id": m["mid"], "merchant_name": m["name"], "merchant_city": m["city"],
            "merchant_country": m["country"], "mcc": m["mcc"], "store_id": m["store"],
            "terminal_id": g.choice(m["tids"]) if r["channel"] != "ECOM" else "",
            "channel": r["channel"], "pos_entry_mode": r["entry"], "wallet_type": r["wallet"],
            "recurring_indicator": ("Subscription" if r["recurring"] else ""),
            "three_ds_version": r["three_ds_version"], "eci": r["eci"], "liability_shift": r["liability_shift"],
            "sca_exemption": r["sca_exemption"], "cvv_result": r["cvv_result"], "avs_result": r["avs_result"],
            "currency": r["currency"], "settlement_currency": r["currency"],
            "ip_address": (f"{g.choice(['198.51.100', '203.0.113', '192.0.2'])}.{g.rng.integers(1, 255)}"
                           if r["channel"] == "ECOM" else ""),
            "shopper_country": (c["issuer_cc"] if not r["fraud"] else g.choice(["NG", "RU", "VN", "US", "BR", "GB"]))
            if r["channel"] == "ECOM" else "",
            "risk_score": r["risk"], "_true_fraud": int(r["fraud"]),
            "order_reference": (f"ORD-{g.digits(8)}" if r["channel"] == "ECOM" else f"R{m['store'][1:]}-{g.digits(6)}"),
        }
        tip = round(r["amount"] * g.choice([0.1, 0.125, 0.15]), 2) if (m["mcc"] in ("5812", "5813") and r["channel"] == "POS" and g.u() < 0.3) else 0.0
        cashback = float(g.choice([10, 20, 50])) if (m["mcc"] == "5411" and r["channel"] == "POS" and c["card_type"] == "DEBIT"
                                                     and c["issuer_cc"] == "GB" and g.u() < 0.04) else 0.0
        amount = round(r["amount"] + tip + cashback, 2)
        two_step = m["delayed_capture"] and r["channel"] in ("ECOM", "MOTO", "POS") and m["mcc"] in ("7011", "7512") or \
            (m["delayed_capture"] and r["channel"] == "ECOM")
        t = r["t_utc"]
        settle = busday(t, int(g.choice([1, 2], p=[.7, .3])))
        status_fields = {"response_code": r["resp"], "response_status": "Authorised" if approved else "Refused",
                         "decline_reason": "" if approved else refusal_text.get(r["resp"], "Refused"),
                         "auth_code": f"{g.digits(6)}" if approved else ""}
        cb = {"chargeback_flag": False, "chargeback_reason": "", "chargeback_date": pd.NaT}
        if approved and (r["fraud"] and g.u() < 0.75):
            cb = {"chargeback_flag": True, "chargeback_reason": {"VISA": "10.4", "MC": "4837", "AMEX": "F29"}.get(c["scheme"], "4837"),
                  "chargeback_date": (t + pd.Timedelta(days=int(g.rng.integers(10, 75)))).normalize()}
        elif approved and g.u() < 0.0025:
            cb = {"chargeback_flag": True, "chargeback_reason": g.choice(
                {"VISA": ["13.1", "13.3", "12.6.1", "13.2"], "MC": ["4853", "4834", "4841"], "AMEX": ["C08", "C28"]}.get(c["scheme"], ["4853"])),
                "chargeback_date": (t + pd.Timedelta(days=int(g.rng.integers(15, 90)))).normalize()}
        if two_step:
            auth_id = psp_ref()
            rows.append({**base, **status_fields, "_rid": f"r{len(rows)}", "transaction_id": auth_id,
                         "original_transaction_id": "", "transaction_type": "AUTHORISATION", "transaction_timestamp": t,
                         "posting_date": pd.NaT, "amount": amount, "settlement_amount": None, "tip_amount": tip,
                         "cashback_amount": cashback, "interchange_fee": None, "scheme_fee": None, "acquirer_fee": None,
                         "net_settlement_amount": None, "chargeback_flag": False, "chargeback_reason": "",
                         "chargeback_date": pd.NaT})
            if not approved:
                continue
            if g.u() < 0.03:
                rows.append({**base, **status_fields, "_rid": f"r{len(rows)}", "transaction_id": psp_ref(),
                             "original_transaction_id": auth_id, "transaction_type": "CANCELLATION",
                             "transaction_timestamp": t + pd.Timedelta(hours=float(g.rng.uniform(1, 72))),
                             "posting_date": pd.NaT, "amount": amount, "settlement_amount": None, "tip_amount": 0.0,
                             "cashback_amount": 0.0, "interchange_fee": None, "scheme_fee": None, "acquirer_fee": None,
                             "net_settlement_amount": None, "chargeback_flag": False, "chargeback_reason": "",
                             "chargeback_date": pd.NaT, "auth_code": ""})
                continue
            cap_amt = round(amount * (g.choice([1.0, 1.0, 1.0, 0.9, 1.15, 1.3]) if m["mcc"] in ("7011", "7512") else 1.0), 2)
            tc = t + pd.Timedelta(hours=float(g.rng.uniform(0.5, 96 if m["mcc"] in ("7011", "7512") else 30)))
            ic, sf, mk = fees(cap_amt, c, r["channel"], cap_amt)
            rows.append({**base, **status_fields, **cb, "_rid": f"r{len(rows)}", "transaction_id": psp_ref(),
                         "original_transaction_id": auth_id, "transaction_type": "CAPTURE", "transaction_timestamp": tc,
                         "posting_date": busday(tc, 1), "amount": cap_amt, "settlement_amount": cap_amt, "tip_amount": tip,
                         "cashback_amount": cashback, "interchange_fee": ic, "scheme_fee": sf, "acquirer_fee": mk,
                         "net_settlement_amount": round(cap_amt - (ic or 0) - sf - mk, 2)})
            sale_id, sale_amt, sale_t = rows[-1]["transaction_id"], cap_amt, tc
        else:
            ic, sf, mk = fees(amount, c, r["channel"], amount) if approved else (None, None, None)
            rows.append({**base, **status_fields, **cb, "_rid": f"r{len(rows)}", "transaction_id": psp_ref(),
                         "original_transaction_id": "", "transaction_type": "SALE", "transaction_timestamp": t,
                         "posting_date": settle if approved else pd.NaT, "amount": amount,
                         "settlement_amount": amount if approved else None, "tip_amount": tip, "cashback_amount": cashback,
                         "interchange_fee": ic, "scheme_fee": sf, "acquirer_fee": mk,
                         "net_settlement_amount": round(amount - (ic or 0) - sf - mk, 2) if approved else None})
            if not approved:
                continue
            sale_id, sale_amt, sale_t = rows[-1]["transaction_id"], amount, t
        if g.u() < 0.045 and not r["fraud"]:
            ra = round(sale_amt * (1.0 if g.u() < 0.7 else float(g.rng.uniform(0.2, 0.9))), 2)
            tr = sale_t + pd.Timedelta(days=float(g.rng.uniform(0.2, 25)))
            sf = round(ra * 0.0008 + 0.01, 4)
            rows.append({**base, "response_code": "00", "response_status": "Authorised", "decline_reason": "",
                         "auth_code": "", "chargeback_flag": False, "chargeback_reason": "", "chargeback_date": pd.NaT,
                         "_rid": f"r{len(rows)}", "transaction_id": psp_ref(), "original_transaction_id": sale_id,
                         "transaction_type": "REFUND", "transaction_timestamp": tr, "posting_date": busday(tr, 1),
                         "amount": -ra, "settlement_amount": -ra, "tip_amount": 0.0, "cashback_amount": 0.0,
                         "interchange_fee": None, "scheme_fee": sf, "acquirer_fee": 0.0,
                         "net_settlement_amount": round(-ra - sf, 2), "risk_score": None})
    clean = pd.DataFrame(rows).sort_values("transaction_timestamp").reset_index(drop=True)
    clean["card_pan_masked"] = None   # not exposed by the PSP

    # ---------- native rendering ----------
    n = clean
    money = lambda s: s.map(lambda v: "" if v is None or pd.isna(v) else f"{v:.2f}")
    money4 = lambda s: s.map(lambda v: "" if v is None or pd.isna(v) else f"{v:.4f}")
    native = pd.DataFrame({
        "_rid": n["_rid"], "transaction_id": n["transaction_id"],
        "pspReference": n["transaction_id"], "originalReference": n["original_transaction_id"],
        "merchantReference": n["order_reference"], "merchantAccountCode": n["merchant_id"],
        "merchantName": n["merchant_name"], "storeId": n["store_id"], "terminalId": n["terminal_id"],
        "mcc": n["mcc"], "merchantCity": n["merchant_city"], "merchantCountry": n["merchant_country"],
        "eventType": n["transaction_type"],
        "creationDate": n["transaction_timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z",
        "settlementDate": n["posting_date"].dt.strftime("%Y-%m-%d").fillna(""),
        "paymentMethod": n["card_scheme"].map({"VISA": "visa", "MC": "mc", "AMEX": "amex", "JCB": "jcb", "UNIONPAY": "cup"}),
        "fundingSource": n["card_type"], "cardCategory": n["card_product"], "cardBin": n["card_bin"],
        "cardSummary": n["card_last4"], "expiryDate": n["card_expiry"].map(lambda s: f"{s[5:7]}/{s[:4]}"),
        "issuerCountry": n["issuer_country"],
        "shopperInteraction": n["channel"].map({"ECOM": "Ecommerce", "POS": "POS", "MOTO": "Moto"}),
        "posEntryMode": n["pos_entry_mode"].map({"CHIP": "CHIP_PIN", "CONTACTLESS": "CONTACTLESS", "MAGSTRIPE": "SWIPE",
                                                 "ECOM": "ECOMMERCE", "MANUAL": "KEYED", "COF": "CREDENTIAL_ON_FILE"}),
        "walletType": n["wallet_type"].map({"APPLE_PAY": "applepay", "GOOGLE_PAY": "googlepay", "SAMSUNG_PAY": "samsungpay", "": ""}),
        "recurringModel": n["recurring_indicator"],
        "threeDSVersion": n["three_ds_version"], "eci": n["eci"],
        "liabilityShift": n["liability_shift"].map({True: "true", False: "false"}),
        "scaExemption": n["sca_exemption"].map({"LVP": "lowValue", "TRA": "transactionRiskAnalysis", "MIT": "", "": ""}),
        "cvcResult": n["cvv_result"].map({"M": "1 Matches", "N": "2 Does not match", "P": "3 Not checked",
                                          "U": "6 No CVC provided", "": ""}),
        "avsResult": n["avs_result"].map({"Y": "1 Address and postal code matches", "Z": "6 Postal code matches",
                                          "A": "2 Address matches", "N": "7 Neither matches", "U": "0 Unknown", "": ""}),
        "resultCode": n["response_status"], "refusalReason": n["decline_reason"], "authCode": n["auth_code"],
        "acquirerResponseCode": n["response_code"],
        "currency": n["currency"], "amount": money(n["amount"]), "tipAmount": money(n["tip_amount"]),
        "cashbackAmount": money(n["cashback_amount"]),
        "settlementCurrency": n["settlement_currency"], "settlementAmount": money(n["settlement_amount"]),
        "interchangeFee": money4(n["interchange_fee"]), "schemeFee": money4(n["scheme_fee"]),
        "acquirerMarkup": money(n["acquirer_fee"]), "netPayable": money(n["net_settlement_amount"]),
        "shopperIp": n["ip_address"], "shopperCountry": n["shopper_country"],
        "riskScore": n["risk_score"].map(lambda v: "" if v is None or pd.isna(v) else str(int(v))),
        "isChargeback": n["chargeback_flag"].map({True: "true", False: "false"}),
        "chargebackReasonCode": n["chargeback_reason"],
        "chargebackDate": n["chargeback_date"].dt.strftime("%Y-%m-%d").fillna(""),
        "batchNumber": [f"{zlib.crc32((m + str(d)[:10]).encode()) % 100000:05d}" for m, d in zip(n["merchant_id"], n["transaction_timestamp"])],
        "apiVersion": [g.choice(["v68", "v70", "v71"], p=[.1, .3, .6]) for _ in range(len(n))],
        "deviceType": [g.choice(["Mobile", "Desktop", "Tablet"], p=[.62, .32, .06]) if ch == "ECOM" else ""
                       for ch in n["channel"]],
    })
    nz = Noise(g, to_str_frame(native))
    NA = ("", "null", "N/A")
    # systematic integration bug: one online store reported amounts in pence for two weeks
    ecom_mids = n.loc[n["channel"] == "ECOM", "merchant_id"].value_counts()
    bug_mid = ecom_mids.index[0]
    bug_mask = (native["merchantAccountCode"] == bug_mid) & n["transaction_timestamp"].between("2025-10-01", "2025-10-15")
    for i in native.index[bug_mask]:
        old = nz.df.at[i, "amount"]
        if old:
            nz.df.at[i, "amount"] = str(int(round(float(old) * 100)))
            nz.note(nz.df.at[i, "_rid"], "amount", "systematic_unit_error_minor_units", old, nz.df.at[i, "amount"])
    nz.missing("shopperIp", 0.03, NA)
    nz.missing("deviceType", 0.06, NA)
    nz.missing("issuerCountry", 0.02, NA)
    nz.custom("issuerCountry", 0.004, lambda v: "XX", "unknown_country_placeholder")
    nz.missing("cardCategory", 0.03, NA)
    nz.missing("merchantCity", 0.01, NA)
    nz.missing("riskScore", 0.02, NA)
    nz.missing("threeDSVersion", 0.02, NA)
    nz.missing("terminalId", 0.01, NA)
    nz.missing("fundingSource", 0.01, NA)
    nz.variants("paymentMethod", 0.05, {"visa": ["Visa", "VISA"], "mc": ["mastercard", "MasterCard", "MC"],
                                        "amex": ["AmEx", "AMEX", "american_express"], "cup": ["unionpay"]})
    nz.variants("liabilityShift", 0.04, {"true": ["1", "TRUE", "Y", "yes"], "false": ["0", "FALSE", "N", "no"]})
    nz.variants("isChargeback", 0.03, {"true": ["1", "TRUE", "Y"], "false": ["0", "FALSE", "N", ""]})
    nz.variants("fundingSource", 0.02, {"DEBIT": ["debit", "Debit"], "CREDIT": ["credit", "Credit"],
                                        "PREPAID": ["prepaid", "PREPAID_RELOADABLE"]})
    nz.variants("resultCode", 0.01, {"Authorised": ["AUTHORISED", "Authorized", "Approved"], "Refused": ["REFUSED", "Declined"]})
    nz.custom("amount", 0.15, lambda v: v.lstrip("-"), "refund_sign_inconsistent", native["eventType"] == "REFUND")
    nz.custom("interchangeFee", 0.02, lambda v: "-" + v, "fee_sign_inconsistent")
    nz.custom("acquirerMarkup", 0.02, lambda v: "-" + v, "fee_sign_inconsistent")
    nz.custom("amount", 0.004, lambda v: "£" + v, "currency_symbol_in_amount", native["currency"] == "GBP")
    nz.custom("creationDate", 0.03, lambda v: pd.Timestamp(v).tz_convert("Europe/London").isoformat(timespec="milliseconds"),
              "timestamp_with_offset_mixed")
    nz.custom("creationDate", 0.01, lambda v: str(int(pd.Timestamp(v).timestamp() * 1000)), "epoch_millis_timestamp")
    nz.custom("creationDate", 0.01, lambda v: pd.Timestamp(v).tz_convert("Europe/London").strftime("%d/%m/%Y %H:%M"),
              "date_format_inconsistent")
    nz.custom("cardBin", 0.06, lambda v: v + g.digits(2), "bin_length_6_vs_8")
    nz.custom("cardSummary", 0.9, lambda v: v.lstrip("0") or "0", "leading_zeros_stripped",
              native["cardSummary"].str.startswith("0") & (g.rng.random(len(native)) < 0.04))
    nz.custom("mcc", 0.7, lambda v: v.lstrip("0"), "leading_zeros_stripped", native["mcc"] == "0742")
    nz.custom("expiryDate", 0.03, lambda v: g.choice([v[:3] + v[-2:], f"{v[-4:]}-{v[:2]}"]), "expiry_format_inconsistent")
    nz.variants("currency", 0.01, {"GBP": ["gbp", "£", "GBP "], "EUR": ["eur", "€"]})
    nz.custom("merchantName", 0.06, lambda v: g.choice([v.upper(), v + " #" + g.digits(2), v.replace(" ", "")]),
              "merchant_name_variant")
    for i in nz._rows("merchantName", 0.03):
        old = nz.df.at[i, "merchantName"]
        nz.df.at[i, "merchantName"] = old.split(" ")[0].upper() + " TRADING LTD"
        nz.note(nz.df.at[i, "_rid"], "merchantName", "legal_name_instead_of_dba", old, nz.df.at[i, "merchantName"])
    nz.whitespace("merchantName", 0.02)
    nz.variants("chargebackReasonCode", 0.2, {"10.4": ["104", "VISA-10.4", "10.4 Other Fraud CNP"],
                                              "4837": ["MC4837", "4837 No Cardholder Authorization"],
                                              "13.1": ["131", "13.1 Merchandise Not Received"]})
    nz.custom("interchangeFee", 0.03, lambda v: f"{float(v):.2f}", "inconsistent_decimal_places")
    nz.custom("merchantCountry", 0.02, lambda v: {"GB": "UK", "IE": "IRL"}.get(v, v), "non_iso_country_code")
    # test cards (well-known scheme test BINs) leaking into production export
    for i in nz._rows("cardBin", 0.002):
        old = nz.df.at[i, "cardBin"]
        nz.df.at[i, "cardBin"], nz.df.at[i, "cardSummary"] = g.choice([("411111", "1111"), ("555555", "4444")])
        nz.df.at[i, "merchantReference"] = "TEST-" + g.digits(4)
        nz.note(nz.df.at[i, "_rid"], "cardBin", "test_card_transaction", old, nz.df.at[i, "cardBin"])
    log: list = []
    # near duplicates: shopper double-submit (new pspReference, same card/amount within seconds)
    nd_src = nz.df[(nz.df["eventType"] == "SALE") & (nz.df["shopperInteraction"] == "Ecommerce")].sample(frac=0.03, random_state=5)
    nd = nd_src.copy()
    nd["_rid"] = nd["_rid"] + "_nd"
    nd["pspReference"] = [f"{g.digits(4)}{g.digits(12)}" for _ in range(len(nd))]
    nd["transaction_id"] = nd["pspReference"]
    nd["merchantReference"] = nd["merchantReference"]
    for rid, old in zip(nd["_rid"], nd_src["pspReference"]):
        log.append({"_rid": rid, "field": "*", "issue": "near_duplicate_double_submit", "original_value": old,
                    "noisy_value": ""})
    allrows = pd.concat([nz.df, nd]).sort_values(["_rid"], key=lambda s: s.str.extract(r"r(\d+)")[0].astype(int)).reset_index(drop=True)
    dirty = add_exact_duplicates(g, allrows, 0.006, log, issue="exact_duplicate_webhook_redelivery")
    log += nz.log

    colmap = {
        "pspReference": "transaction_id", "originalReference": "original_transaction_id",
        "merchantReference": "order_reference", "merchantAccountCode": "merchant_id", "merchantName": "merchant_name",
        "storeId": "store_id", "terminalId": "terminal_id", "mcc": "mcc", "merchantCity": "merchant_city",
        "merchantCountry": "merchant_country", "eventType": "transaction_type", "creationDate": "transaction_timestamp",
        "settlementDate": "posting_date", "paymentMethod": "card_scheme", "fundingSource": "card_type",
        "cardCategory": "card_product", "cardBin": "card_bin", "cardSummary": "card_last4", "expiryDate": "card_expiry",
        "issuerCountry": "issuer_country", "shopperInteraction": "channel", "posEntryMode": "pos_entry_mode",
        "walletType": "wallet_type", "recurringModel": "recurring_indicator", "threeDSVersion": "three_ds_version",
        "eci": "eci", "liabilityShift": "liability_shift", "scaExemption": "sca_exemption", "cvcResult": "cvv_result",
        "avsResult": "avs_result", "resultCode": "response_status", "refusalReason": "decline_reason",
        "authCode": "auth_code", "acquirerResponseCode": "response_code", "currency": "currency", "amount": "amount",
        "tipAmount": "tip_amount", "cashbackAmount": "cashback_amount", "settlementCurrency": "settlement_currency",
        "settlementAmount": "settlement_amount", "interchangeFee": "interchange_fee", "schemeFee": "scheme_fee",
        "acquirerMarkup": "acquirer_fee", "netPayable": "net_settlement_amount", "shopperIp": "ip_address",
        "shopperCountry": "shopper_country", "riskScore": "risk_score", "isChargeback": "chargeback_flag",
        "chargebackReasonCode": "chargeback_reason", "chargebackDate": "chargeback_date",
        "batchNumber": None, "apiVersion": None, "deviceType": None,
    }
    notes = {"pspReference": "Unique per event; AUTHORISATION / CAPTURE / CANCELLATION / REFUND rows link via originalReference",
             "creationDate": "UTC ISO 8601", "amount": "Major units; refunds negative; includes tip and cashback",
             "cardSummary": "Last 4 digits of PAN", "cardBin": "6-digit BIN (some 8-digit)",
             "interchangeFee": "Empty for Amex/JCB/UnionPay (blended in acquirerMarkup) and for non-settled events",
             "cvcResult": "PSP code + text", "avsResult": "PSP code + text",
             "chargebackReasonCode": "Scheme-specific: Visa 10.x-13.x, Mastercard 48xx, Amex letter codes",
             "shopperIp": "Documentation-range IPs only (RFC 5737)",
             "batchNumber": "Settlement batch - not a payment attribute", "apiVersion": "Integration metadata - not a payment attribute",
             "deviceType": "Shopper device - no canonical field"}
    finalize("ds5_northlight_acquirer_card_transactions", clean, dirty, log, colmap, notes, {"sep": ","},
             "Northlight Payments (UK acquirer / PSP) - three months of merchant card events (sales, pre-auth + capture, "
             "cancellations, refunds) with fees, 3-D Secure results and chargebacks")


# --------------------------------------------------------------------------
# ds6 - US credit-card statement ledger
# --------------------------------------------------------------------------
def build_ds6(g: Gen):
    start, end = "2025-07-01", "2025-12-31"
    products = {"Cash Rewards Visa": ("VISA", 0, 7000, 0.03), "Platinum Mastercard": ("MC", 0, 9000, 0.03),
                "Travel Rewards Visa Signature": ("VISA", 95, 15000, 0.0), "Secured Visa": ("VISA", 0, 800, 0.03),
                "Business Mastercard": ("MC", 0, 20000, 0.0)}
    bins: dict = {}
    cards, accounts = [], []
    for a in range(170):
        prod = g.choice(list(products), p=[.38, .27, .15, .1, .1])
        scheme, afee, limit_mu, ftf = products[prod]
        acct = {"acct": g.digits(12), "member": f"M{g.digits(7)}", "product": prod, "annual_fee": afee,
                "limit": float(round(g.lognorm(limit_mu, 0.4), -2)), "ftf": ftf, "revolver": g.u() < 0.4,
                "autopay": g.u() < 0.55, "anniv": int(g.rng.integers(7, 13)), "late_p": 0.06 if g.u() < 0.2 else 0.0}
        accounts.append(acct)
        holders = [f"{g.choice(EN_FIRST)} {g.choice(EN_LAST)}"]
        if g.u() < 0.25:
            holders.append(f"{g.choice(EN_FIRST)} {holders[0].split(' ', 1)[1]}")
        for h in holders:
            c = make_card(g, "US", scheme, "CREDIT", prod, h, acct["member"], acct["acct"], bins, start)
            c["acct_obj"] = acct
            c["abroad_p"] = 0.12 if "Travel" in prod else c["abroad_p"]
            c["activity"] *= 2.0
            cards.append(c)
    merchants = make_merchants(g, {"US": 1.0, "CA": .08, "MX": .06, "GB": .06, "FR": .04, "IT": .04, "JP": .03,
                                   "DE": .03, "IE": .02, "NL": .02}, per_country=1500)
    midx = index_merchants(merchants)
    base = simulate(g, cards, midx, 9_600, start, end, "US", "US",
                    abroad={"CA": 3, "MX": 3, "GB": 2, "FR": 1.5, "IT": 1.5, "JP": 1, "DE": 1},
                    ecom_foreign={"GB": 2, "IE": 2, "NL": 1, "CA": 1},
                    fraud_card_share=0.06, decline_base=0.0)       # statement: only posted transactions

    rows = []
    cat_of = {m: MCC[m][1] for m in MCC}
    for i, r in enumerate(base):
        c, m = r["card"], r["m"]
        acct = c["acct_obj"]
        if r["resp"] != "00" or (r["channel"] == "ATM" and not r["fraud"] and g.u() < 0.85):
            continue                       # statements only show posted items; cash advances are rare
        ttype = "Cash Advance" if r["channel"] == "ATM" else "Sale"
        foreign = r["currency"] != "USD"
        rate = USD_PER[r["currency"]] * (1 + float(g.rng.normal(0.008, 0.002))) if foreign else None
        usd = round(r["amount"] * rate, 2) if foreign else r["amount"]
        ftf = round(usd * acct["ftf"], 2) if (foreign or m["country"] != "US") else 0.0
        t_local = r["t_local"]
        post = busday(t_local, int(g.choice([0, 1, 1, 2, 3])))
        if r["channel"] == "ECOM":
            desc = f"{m['name'].upper()[:18]}*{g.alnum(6)} 855-555-01{g.digits(2)} {m['state'] or m['country']}"
        elif m["country"] == "US":
            desc = f"{m['name'].upper()[:20]} #{g.digits(4)} {m['city'].upper()[:13]} {m['state']}"
        else:
            desc = f"{m['name'].upper()[:20]} {m['city'].upper()[:13]} {ISO3[m['country']]}"
        dispute = ("Open" if g.u() < .4 else "Won") if (r["fraud"] and g.u() < 0.85) else ""
        reason = "Fraud - card not present" if dispute and r["channel"] == "ECOM" else ("Fraud - card present" if dispute else "")
        if not r["fraud"] and g.u() < 0.004:
            dispute = g.choice(["Open", "Won", "Lost"])
            reason = g.choice(["Merchandise not received", "Duplicate charge", "Not as described", "Cancelled recurring"])
        arn_core = "2" + g.digits(6) + f"{t_local.year % 10}{t_local.dayofyear:03d}" + g.digits(11)
        rows.append({
            "_rid": f"r{i}", "transaction_id": f"T{g.digits(10)}", "transaction_type": ttype,
            "transaction_local_datetime": t_local, "posting_date": post,
            "amount": r["amount"] if foreign else None, "currency": r["currency"] if foreign else "",
            "fx_rate": round(rate, 6) if foreign else None, "billing_amount": usd, "billing_currency": "USD",
            "cardholder_fee": ftf, "card_pan_masked": f"XXXX-XXXX-XXXX-{c['last4']}", "card_last4": c["last4"],
            "card_scheme": c["scheme"], "card_type": "CREDIT", "card_product": acct["product"],
            "cardholder_name": c["name"], "customer_id": acct["member"], "account_id": acct["acct"],
            "merchant_name": m["name"], "merchant_name_location": desc, "merchant_city": m["city"],
            "merchant_state": m["state"], "merchant_postcode": m["zip"], "merchant_country": m["country"],
            "mcc": m["mcc"], "merchant_category": cat_of[m["mcc"]],
            "pos_entry_mode": {"CHIP": "Chip", "CONTACTLESS": "Contactless", "MAGSTRIPE": "Swiped", "MANUAL": "Keyed",
                               "ECOM": "Online", "COF": "Recurring"}[r["entry"]],
            "card_present": r["channel"] in ("POS", "ATM"), "wallet_type": r["wallet"],
            "recurring_indicator": r["recurring"], "auth_code": g.alnum(6), "arn": arn_core + luhn_digit(arn_core),
            "chargeback_flag": dispute, "chargeback_reason": reason,
            "fraud_flag": "Y" if (r["fraud"] and dispute) else "N", "_true_fraud": int(r["fraud"]), "_acct": acct,
        })
        if ttype == "Sale" and not r["fraud"] and g.u() < 0.025:
            back = round(usd * (1.0 if g.u() < .7 else float(g.rng.uniform(.2, .9))), 2)
            rt = post + pd.Timedelta(days=int(g.rng.integers(2, 30)))
            if rt <= pd.Timestamp(end):
                rows.append({**rows[-1], "_rid": f"r{i}_ret", "transaction_id": f"T{g.digits(10)}",
                             "transaction_type": "Return", "transaction_local_datetime": rt - pd.Timedelta(days=1),
                             "posting_date": rt, "billing_amount": -back, "amount": (-r["amount"] if foreign else None),
                             "cardholder_fee": 0.0, "auth_code": "", "chargeback_flag": "", "chargeback_reason": "",
                             "fraud_flag": "N", "_true_fraud": 0, "arn": (lambda s: s + luhn_digit(s))("2" + g.digits(21))})
        if ttype == "Cash Advance":
            rows.append({**{k: rows[-1][k] for k in ("card_pan_masked", "card_last4", "card_scheme", "card_type",
                                                     "card_product", "cardholder_name", "customer_id", "account_id")},
                         "_rid": f"r{i}_caf", "transaction_id": f"T{g.digits(10)}", "transaction_type": "Fee",
                         "transaction_local_datetime": post, "posting_date": post,
                         "billing_amount": round(max(10.0, usd * 0.05), 2), "billing_currency": "USD",
                         "merchant_name_location": "CASH ADVANCE FEE", "merchant_category": "Fees & Adjustments",
                         "fraud_flag": "N", "_true_fraud": 0, "_acct": acct, "cardholder_fee": 0.0})

    # monthly account items: payments, interest, annual & late fees
    months = pd.period_range(start, end, freq="M")
    df_tmp = pd.DataFrame(rows)
    for acct in accounts:
        holder = next(c for c in cards if c["acct_obj"] is acct)
        ident = {"card_pan_masked": f"XXXX-XXXX-XXXX-{holder['last4']}", "card_last4": holder["last4"],
                 "card_scheme": holder["scheme"], "card_type": "CREDIT", "card_product": acct["product"],
                 "cardholder_name": holder["name"], "customer_id": acct["member"], "account_id": acct["acct"],
                 "billing_currency": "USD", "fraud_flag": "N", "_true_fraud": 0, "_acct": acct, "cardholder_fee": 0.0}
        spend = df_tmp[df_tmp["account_id"] == acct["acct"]]
        for p in months:
            stmt = pd.Timestamp(p.end_time.date()) - pd.Timedelta(days=3)
            billed = spend.loc[spend["posting_date"].between(stmt - pd.DateOffset(months=1), stmt), "billing_amount"].sum()
            if billed > 0:
                pay = round(billed if not acct["revolver"] else max(35.0, billed * g.choice([0.03, 0.1, 0.25, 0.5])), 2)
                pdt = stmt + pd.Timedelta(days=int(g.rng.integers(10, 25)))
                if pdt <= pd.Timestamp(end):
                    rows.append({**ident, "_rid": f"p{acct['acct']}{p}", "transaction_id": f"P{g.digits(10)}",
                                 "transaction_type": "Payment", "transaction_local_datetime": pdt, "posting_date": pdt,
                                 "billing_amount": -pay, "merchant_category": "Payment",
                                 "merchant_name_location": "AUTOPAY PAYMENT - THANK YOU" if acct["autopay"]
                                 else "ONLINE PAYMENT - THANK YOU"})
                if acct["revolver"] and billed - pay > 0:
                    rows.append({**ident, "_rid": f"i{acct['acct']}{p}", "transaction_id": f"I{g.digits(10)}",
                                 "transaction_type": "Interest", "transaction_local_datetime": stmt, "posting_date": stmt,
                                 "billing_amount": round((billed - pay) * 0.2449 / 12, 2), "merchant_category": "Interest",
                                 "merchant_name_location": "INTEREST CHARGE ON PURCHASES"})
                if g.u() < acct["late_p"]:
                    rows.append({**ident, "_rid": f"l{acct['acct']}{p}", "transaction_id": f"F{g.digits(10)}",
                                 "transaction_type": "Fee", "transaction_local_datetime": stmt, "posting_date": stmt,
                                 "billing_amount": 32.0, "merchant_category": "Fees & Adjustments",
                                 "merchant_name_location": "LATE FEE"})
            if acct["annual_fee"] and p.month == acct["anniv"]:
                d = pd.Timestamp(p.start_time.date()) + pd.Timedelta(days=4)
                rows.append({**ident, "_rid": f"a{acct['acct']}{p}", "transaction_id": f"F{g.digits(10)}",
                             "transaction_type": "Fee", "transaction_local_datetime": d, "posting_date": d,
                             "billing_amount": float(acct["annual_fee"]), "merchant_category": "Fees & Adjustments",
                             "merchant_name_location": "ANNUAL MEMBERSHIP FEE"})
    clean = pd.DataFrame(rows).sort_values(["posting_date", "transaction_local_datetime"]).reset_index(drop=True)
    # running available credit per account
    bal: dict = {}
    avail = []
    for acct, amt in zip(clean["_acct"], clean["billing_amount"]):
        k = acct["acct"]
        bal[k] = bal.get(k, g.lognorm(acct["limit"] * 0.15, 0.6)) + amt
        avail.append(round(acct["limit"] - bal[k], 2))
    clean["available_balance"] = avail
    clean["transaction_timestamp"] = clean["transaction_local_datetime"].dt.normalize()
    clean = clean.drop(columns=["_acct"])
    clean["recurring_indicator"] = clean["recurring_indicator"].map({True: "Y", False: "N"}).fillna("")
    clean["card_present"] = clean["card_present"].map({True: "Y", False: "N"}).fillna("")

    # ---------- native rendering ----------
    n = clean
    fmt = lambda s: s.map(lambda v: "" if v is None or pd.isna(v) else f"{v:.2f}")
    native = pd.DataFrame({
        "_rid": n["_rid"], "transaction_id": n["transaction_id"],
        "Txn Ref ID": n["transaction_id"],
        "Trans. Date": n["transaction_local_datetime"].dt.strftime("%m/%d/%Y"),
        "Post Date": n["posting_date"].dt.strftime("%m/%d/%Y"),
        "Description": n["merchant_name_location"], "Merchant": n["merchant_name"].fillna(""),
        "Category": n["merchant_category"], "MCC": n["mcc"].fillna(""),
        "Merchant City": n["merchant_city"].fillna(""), "Merchant State": n["merchant_state"].fillna(""),
        "Merchant ZIP": n["merchant_postcode"].fillna(""), "Merchant Country": n["merchant_country"].fillna(""),
        "Type": n["transaction_type"], "Amount": fmt(n["billing_amount"]),
        "Orig. Amount": fmt(n["amount"]), "Orig. Currency": n["currency"].fillna(""), "FX Rate": n["fx_rate"].map(
            lambda v: "" if v is None or pd.isna(v) else f"{v:.6f}"),
        "Foreign Txn Fee": fmt(n["cardholder_fee"]),
        "Card Number": n["card_pan_masked"], "Cardholder": n["cardholder_name"].str.upper(),
        "Account #": n["account_id"].map(lambda s: "****" + s[-4:]), "Member Number": n["customer_id"],
        "Network": n["card_scheme"].map({"VISA": "Visa", "MC": "Mastercard"}), "Product": n["card_product"],
        "Entry Method": n["pos_entry_mode"].fillna(""), "Card Present": n["card_present"],
        "Digital Wallet": n["wallet_type"].fillna("").map(lambda s: s.replace("_", " ").title()),
        "Recurring": n["recurring_indicator"], "Auth Code": n["auth_code"].fillna(""), "Reference #": n["arn"].fillna(""),
        "Available Credit": fmt(n["available_balance"]),
        "Dispute Status": n["chargeback_flag"].fillna(""), "Dispute Reason": n["chargeback_reason"].fillna(""),
        "Fraud Claim": n["fraud_flag"],
        "Statement Period": n["posting_date"].map(lambda d: f"{(d + pd.Timedelta(days=3)):%Y-%m}"),
        "Rewards Pts": n["billing_amount"].map(lambda v: str(int(max(v, 0) * 1.5))),
    })
    nz = Noise(g, to_str_frame(native))
    NA = ("", "N/A", "n/a")
    # export-convention change: a slice of rows exported from a legacy system with inverted signs
    legacy = n["posting_date"].between("2025-11-10", "2025-11-19")
    for i in native.index[legacy]:
        old = nz.df.at[i, "Amount"]
        if old:
            nz.df.at[i, "Amount"] = old[1:] if old.startswith("-") else "-" + old
            nz.note(nz.df.at[i, "_rid"], "Amount", "systematic_sign_convention_inverted", old, nz.df.at[i, "Amount"])
    nz.missing("MCC", 0.03, NA, mask=native["Type"].isin(["Sale", "Return"]))
    nz.missing("Category", 0.02, NA)
    nz.missing("Merchant", 0.04, NA)
    nz.missing("Merchant City", 0.03, NA)
    nz.missing("Merchant ZIP", 0.05, NA)
    nz.missing("Auth Code", 0.02, NA)
    nz.missing("Fraud Claim", 0.08, NA)
    nz.missing("Entry Method", 0.03, NA)
    nz.missing("Available Credit", 0.01, NA)
    nz.missing("Reference #", 0.01, NA)
    nz.custom("Merchant ZIP", 0.5, lambda v: v.lstrip("0"), "leading_zeros_stripped", native["Merchant ZIP"].str.startswith("0"))
    nz.custom("Merchant ZIP", 0.05, lambda v: v + "-" + g.digits(4), "zip_plus4_mixed")
    nz.variants("Merchant State", 0.03, {k: [v, v.upper(), k.lower()] for k, v in STATE_NAME.items()})
    nz.custom("Amount", 0.04, lambda v: ("-$" + v[1:]) if v.startswith("-") else "$" + v, "currency_symbol_in_amount")
    nz.custom("Amount", 0.03, lambda v: f"({v[1:]})", "accounting_negative_parentheses",
              native["Amount"].str.startswith("-"))
    nz.custom("Amount", 0.01, lambda v: f"{float(v):,.2f}", "thousand_separator_in_amount",
              native["Amount"].map(lambda s: len(s.lstrip("-")) > 6))
    nz.custom("Trans. Date", 0.02, lambda v: pd.Timestamp(v).strftime("%Y-%m-%d"), "date_format_inconsistent")
    nz.custom("Trans. Date", 0.02, lambda v: pd.Timestamp(v).strftime("%m/%d/%y"), "two_digit_year")
    nz.custom("Post Date", 0.01, lambda v: pd.Timestamp(v).strftime("%b %d, %Y"), "date_format_inconsistent")
    for i in nz._rows("Trans. Date", 0.003):
        a, b = nz.df.at[i, "Trans. Date"], nz.df.at[i, "Post Date"]
        if a != b and len(a) == 10 and len(b) == 10:
            nz.df.at[i, "Trans. Date"], nz.df.at[i, "Post Date"] = b, a
            nz.note(nz.df.at[i, "_rid"], "Trans. Date", "transaction_date_after_posting_date", a, b)
    nz.custom("Cardholder", 0.05, lambda v: g.choice([f"{v.split(' ', 1)[-1]}, {v.split(' ')[0]}",
                                                      f"{v[0]} {v.split(' ', 1)[-1]}", v.title()]), "name_format_variant")
    nz.mojibake("Cardholder", 0.3)
    nz.mojibake("Merchant", 0.3)
    nz.variants("Category", 0.05, {"Dining": ["Restaurants", "Food & Drink"], "Groceries": ["Supermarkets", "Grocery"],
                                   "Travel": ["Travel/Entertainment", "Airfare & Hotels"], "Fuel": ["Gas", "Gasoline"],
                                   "Shopping": ["Merchandise", "Retail"]})
    nz.custom("Card Number", 0.04, lambda v: g.choice(["************" + v[-4:], v[-4:], "x" + v[-4:]]),
              "masking_format_inconsistent")
    nz.custom("FX Rate", 0.01, lambda v: f"{1 / float(v):.6f}", "fx_rate_inverted")
    nz.custom("Orig. Currency", 0.02, lambda v: CCY_NUM.get(v, v), "numeric_currency_code_mixed")
    nz.variants("Fraud Claim", 0.03, {"Y": ["Yes", "TRUE", "1"], "N": ["No", "FALSE", "0"]})
    nz.variants("Dispute Status", 0.1, {"Open": ["OPEN", "Pending"], "Won": ["Resolved - Credit Issued", "WON"],
                                        "Lost": ["Resolved - Merchant Favor"]})
    nz.custom("Merchant", 0.02, lambda v: g.choice(["N/A", "UNKNOWN MERCHANT"]), "placeholder_text")
    nz.whitespace("Description", 0.02)
    nz.custom("Description", 0.02, lambda v: v[:22], "descriptor_truncated")
    nz.custom("MCC", 0.5, lambda v: v.lstrip("0"), "leading_zeros_stripped", native["MCC"] == "0742")
    log: list = []
    # merchant double charges (genuine near duplicates customers then dispute)
    src = nz.df[nz.df["Type"] == "Sale"].sample(frac=0.003, random_state=6)
    nd = src.copy()
    nd["_rid"] = nd["_rid"] + "_dc"
    nd["Txn Ref ID"] = [f"T{g.digits(10)}" for _ in range(len(nd))]
    nd["transaction_id"] = nd["Txn Ref ID"]
    nd["Reference #"] = [(lambda s: s + luhn_digit(s))("2" + g.digits(21)) for _ in range(len(nd))]
    for rid, old in zip(nd["_rid"], src["Txn Ref ID"]):
        log.append({"_rid": rid, "field": "*", "issue": "near_duplicate_double_charge", "original_value": old, "noisy_value": ""})
    merged = pd.concat([nz.df, nd])
    merged["_o"] = merged.index
    merged = merged.sort_values(["_o", "_rid"]).drop(columns="_o").reset_index(drop=True)
    dirty = add_exact_duplicates(g, merged, 0.004, log)
    log += nz.log

    colmap = {
        "Txn Ref ID": "transaction_id", "Trans. Date": "transaction_local_datetime", "Post Date": "posting_date",
        "Description": "merchant_name_location", "Merchant": "merchant_name", "Category": "merchant_category",
        "MCC": "mcc", "Merchant City": "merchant_city", "Merchant State": "merchant_state",
        "Merchant ZIP": "merchant_postcode", "Merchant Country": "merchant_country", "Type": "transaction_type",
        "Amount": "billing_amount", "Orig. Amount": "amount", "Orig. Currency": "currency", "FX Rate": "fx_rate",
        "Foreign Txn Fee": "cardholder_fee", "Card Number": "card_pan_masked", "Cardholder": "cardholder_name",
        "Account #": "account_id", "Member Number": "customer_id", "Network": "card_scheme", "Product": "card_product",
        "Entry Method": "pos_entry_mode", "Card Present": "card_present", "Digital Wallet": "wallet_type",
        "Recurring": "recurring_indicator", "Auth Code": "auth_code", "Reference #": "arn",
        "Available Credit": "available_balance", "Dispute Status": "chargeback_flag",
        "Dispute Reason": "chargeback_reason", "Fraud Claim": "fraud_flag",
        "Statement Period": None, "Rewards Pts": None,
    }
    notes = {"Trans. Date": "Merchant-local transaction date MM/DD/YYYY", "Post Date": "MM/DD/YYYY",
             "Amount": "USD billed amount: debits positive, payments/returns negative",
             "Orig. Amount": "Only for foreign-currency transactions (structural blank otherwise)",
             "Description": "Statement descriptor (name + store + city + state/country)",
             "Merchant": "Enriched clean merchant name; blank for payments, fees, interest",
             "Account #": "Masked, last 4 digits of the account number", "Reference #": "23-digit ARN with Luhn check digit",
             "Dispute Status": "Cardholder dispute (chargeback) status: blank/Open/Won/Lost",
             "Statement Period": "Billing cycle - not a payment attribute", "Rewards Pts": "Loyalty - not a payment attribute"}
    finalize("ds6_greatplains_us_card_statement", clean, dirty, log, colmap, notes, {"sep": ","},
             "Great Plains Card Bank (US credit-card issuer) - six months of posted statement lines: purchases, "
             "returns, cash advances, payments, interest, fees, disputes and fraud claims")


if __name__ == "__main__":
    build_ds4(Gen(SEED + 4))
    build_ds5(Gen(SEED + 5))
    build_ds6(Gen(SEED + 6))
