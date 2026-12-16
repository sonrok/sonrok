# Synthetic card payment datasets for testing Trident

Three synthetic **card payment** datasets of about 10,000 rows each. They are built on the same logic as the account-to-account (A2A) set. Each one shows card payments from a different place in the card value chain: an **issuer**, an **acquirer/PSP** and an **issuer's statement ledger**. Because of that, the column names, formats, record types and missingness all differ. Ground truth is included so you can score Trident's **auto-mapping**, its **data-quality** findings and any **fraud** logic.

All people, merchants, banks, BINs and references are fictitious. **No full card numbers are generated**: cards only ever appear masked, or as BIN + last 4 digits. Shopper IPs come from the RFC 5737 documentation ranges.

## Files

| File | What it is |
|---|---|
| `data/ds4_hellas_issuer_card_authorisations.csv` | **Greek issuer authorisation log** (March 2025). **`|` separator.** Uses ISO 8583 data-element names (`DE004_AMT_TXN`, `DE039_RESP_CODE`, `DE043_CARD_ACCEPTOR_NAME_LOC` …). Amounts are in minor units, zero-padded. Currency codes are numeric. Dates in the ISO 8583 fields have no year. Includes declines, 0400 reversals, stand-in advices and confirmed-fraud labels. |
| `data/ds5_northlight_acquirer_card_transactions.csv` | **UK acquirer/PSP merchant export** (Sep–Nov 2025), with camelCase names. Contains sales, pre-auth + capture (hotels, car rental, online), cancellations and refunds linked through `originalReference`. Also has interchange, scheme and markup fees, net payout, 3-D Secure/ECI, SCA exemptions, CVC/AVS results, tips, cash-back and chargebacks (Visa / Mastercard / Amex reason codes). |
| `data/ds6_greatplains_us_card_statement.csv` | **US credit-card statement ledger** (Jul–Dec 2025), with "Title Case" names. Posted items only: purchases, returns, cash advances, payments, interest, annual/late/cash-advance fees. Includes statement descriptors, foreign-currency fields, a running available credit, disputes and fraud claims. |
| `ground_truth/<ds>_column_mapping.json` | Maps every source column to its canonical field (`null` = should be ignored), with notes on format quirks. |
| `ground_truth/<ds>_clean.csv` | Noise-free records with canonical names, plus **`_true_fraud`**: the real fraud label, before any reporting gaps. |
| `ground_truth/<ds>_noise_log.csv` | Every injected issue: `row_number` (line in the dirty file, header = 1), `transaction_id`, `source_column`, `canonical_field`, `issue`, `original_value`, `noisy_value`. |
| `generate_card_datasets.py` | Generator. Deterministic, needs only numpy + pandas. Run `python3 generate_card_datasets.py` to rebuild. |

## Canonical target schema (72 fields)

Each dataset covers a different subset (35–53 columns); see `canonical_fields_not_present` in each mapping file. The full list, with descriptions, is `CANONICAL` in the generator. The groups are:

- **Identity / linkage:** `transaction_id, original_transaction_id, message_type, transaction_type, rrn, stan, arn, auth_code, order_reference`
- **Time:** `transaction_timestamp, transaction_local_datetime, posting_date`
- **Money:** `amount, currency, billing_amount, billing_currency, fx_rate, cardholder_fee, settlement_amount, settlement_currency, interchange_fee, scheme_fee, acquirer_fee, net_settlement_amount, tip_amount, cashback_amount, available_balance`
- **Card / cardholder:** `card_pan_masked, card_bin, card_last4, card_expiry, card_scheme, card_type, card_product, issuer_country, cardholder_name, customer_id, account_id`
- **Merchant:** `merchant_id, merchant_name, merchant_name_location, merchant_city, merchant_state, merchant_postcode, merchant_country, mcc, merchant_category, terminal_id, store_id, acquirer_id`
- **Acceptance / security:** `channel, pos_entry_mode, card_present, wallet_type, recurring_indicator, eci, three_ds_version, liability_shift, sca_exemption, cvv_result, avs_result, ip_address, shopper_country`
- **Outcome / risk:** `response_code, response_status, decline_reason, risk_score, fraud_flag, fraud_reported_date, chargeback_flag, chargeback_reason, chargeback_date`

## Mapping challenges built in

- **Three naming styles for the same idea:** `DE039_RESP_CODE` / `acquirerResponseCode`; `DE042_CARD_ACCEPTOR_ID` / `merchantAccountCode`; `DE018_MCC` / `mcc` / `MCC`; `DE038_AUTH_ID_RESP` / `authCode` / `Auth Code`.
- **Split and combined fields:** local date and time are in separate columns (`DE012`/`DE013`). `DE043` packs name + city + country into 40 fixed-width characters, and statement `Description` packs name + store + city + state.
- **Different amount fields:** transaction vs billing vs settlement vs net amount. On the statement, `Amount` is the **billing** amount and `Orig. Amount` is the transaction amount.
- **Encoded values that need a code table:** processing code `000000`/`010000`/`200000`, POS entry `051`/`071`/`812`, numeric currency `978`, `DE010` conversion-rate format, product codes `VCL`/`MGD`.
- **Sources disagree on what they expose:** the issuer sees no cardholder name in the auth log, the acquirer sees no PAN or customer ID, and the statement has no declines.
- **Columns that should not be mapped:** `STIP_IND`, `HOST_NODE`, `SRC_FILE_SEQ`, `batchNumber`, `apiVersion`, `deviceType`, `Statement Period`, `Rewards Pts`.

## Realism of the underlying data

- **Spending:** 32 merchant categories (MCCs), each with its own amount distribution, e-commerce share, recurring share and time-of-day profile.
- **Card use:** cardholder activity follows a Zipf distribution. Card-present vs card-not-present use and cross-border/travel spend vary per card.
- **Entry modes:** contactless dominates in the EU/UK, with contactless limits (€50 / £100) and wallets (Apple / Google / Samsung Pay). The US has more chip and magstripe use.
- **Authentication:** PSD2/SCA applies in the EU/UK: 3-D Secure 2.x with scheme-specific ECIs (Visa 05/06/07, Mastercard 02/01/00), plus low-value, TRA and merchant-initiated (MIT) exemptions. 3-D Secure is rare in the US.
- **Declines:** ISO 8583 response codes with channel-specific reasons (51, 05, 55, 54, N7, 1A for SCA, 59 for suspected fraud …).
- **Fraud:**
  - Compromised cards produce bursts: card testing with small amounts, then high-risk card-not-present merchants (electronics, gaming, money transfer, jewellery), skimmed magstripe use abroad, or ATM withdrawals.
  - Fraud transactions get higher risk scores and are declined more often.
  - **Label noise is deliberate:** about 12% of real fraud is never reported, and a few legitimate transactions are wrongly claimed as fraud. Compare against `_true_fraud`.
- **Acquirer economics:** interchange follows UK/EEA caps (0.2% debit / 0.3% credit), with higher rates for commercial and out-of-region cards. Amex, JCB and UnionPay carry a blended charge instead. Net payout reconciles to within rounding.
- **Statements:** payments follow transactor vs revolver behaviour, interest is charged on revolving balances, annual and late fees appear, and available credit is a running balance. ARNs have valid Luhn check digits.
- **Time zones:** timestamps are timezone-correct, including the EU daylight-saving change on 30 March 2025 in ds4.

## Noise and missingness injected

| Category | Examples |
|---|---|
| Structural missingness | Auth code / settle date blank on declines, ECI/3DS/IP blank for card-present, fees blank on authorisations and refusals, interchange blank for Amex, foreign-currency fields blank for domestic, merchant fields blank for payments/fees/interest, risk score blank on stand-in |
| Random missingness | `""`, `NULL`, `null`, `N/A`, whitespace |
| Amounts | Minor-unit fields with leading zeros stripped or written in major units. **Systematic** errors: one online merchant reported pence for two weeks (ds5), and a legacy export slice has inverted signs (ds6). Also refund and fee sign inconsistencies, `$`/`£` symbols, `(123.45)` negatives, mixed decimal places |
| Codes | Leading zeros lost (`05`→`5`, MCC `0742`→`742`, ECI, ZIP `02108`→`2108`), alpha vs numeric currency, `UK` instead of `GB`, `XX` country, 6- vs 8-digit BINs, invalid MCCs |
| Cards | Different PAN masking styles, expiry YYMM/MMYY swapped or in mixed formats, known scheme test cards (`411111…1111`) in production |
| Dates / times | Local vs UTC vs offset timestamps, epoch milliseconds, two-digit years, mixed formats, transaction date later than posting date |
| Text | Greek-script merchant names (some read as cp1253→latin-1 mojibake), UTF-8 mojibake, collapsed fixed-width padding, DBA vs legal name, case/whitespace, truncated descriptors, name formats like `SMITH, JOHN` |
| Categories | Scheme/brand spellings, boolean spellings (`true`/`1`/`Y`/`yes`), status synonyms, chargeback-code formats (`10.4`/`104`/`VISA-10.4`), category labels |
| Records | Exact duplicates (double export / webhook redelivery), near-duplicate double submissions and merchant double charges, test merchants, label noise on fraud |
