# Synthetic A2A payment datasets for testing Trident

Three synthetic **account-to-account (credit transfer)** datasets of about 10,000 rows each. Each one looks like an export from a different bank's system. They all describe the same kind of event, but they use different column names, languages, formats and conventions. They include the noise and missingness you would expect in real payment data. Ground truth is provided so you can score Trident's **auto-mapping** and its **data-quality** findings.

All names, banks, BICs and account numbers are fictitious. IBANs and US ABA routing numbers have valid checksums, unless noise deliberately broke them.

## Files

| File | What it is |
|---|---|
| `data/ds1_rheinwald_sepa_transfers.csv` | German bank, SEPA SCT / SCT Inst / on-us. **`;` separator, decimal comma, UTF-8 with BOM**. Column names are ISO 20022 abbreviations plus German (`DbtrNm`, `CdtrAcct`, `Betrag`, `Valuta`, `Kanal`, `KdNr`). |
| `data/ds2_thamesgate_uk_payments.csv` | UK bank: Faster Payments (single, standing order, forward-dated), BACS, CHAPS and internal transfers. snake_case names. Accounts are sort code + account number (no IBAN or BIC). Date and time are in separate columns, with dates as DD/MM/YYYY. Includes Confirmation of Payee and running balance. |
| `data/ds3_meridian_us_wires_ach.csv` | US bank: incoming **and** outgoing ACH, Fedwire, RTP and SWIFT (MT103 and pacs.008) in 15 currencies. Core-banking "Title Case" names (`Ordering Customer`, `Bene Acct / IBAN`, `Dr/Cr`, `USD Equiv`). Includes FX rate, base-currency amount and the sanctions-hold status. |
| `ground_truth/<ds>_column_mapping.json` | Maps every source column to its canonical field (`null` = not a payment attribute, so it should be ignored). Also has notes, file-format hints and the canonical fields missing from that dataset. |
| `ground_truth/<ds>_clean.csv` | Noise-free version (10,000 unique transactions) using canonical column names. |
| `ground_truth/<ds>_noise_log.csv` | Every issue that was injected: `row_number` (line in the dirty file, header = 1), `transaction_id`, `source_column`, `canonical_field`, `issue`, `original_value`, `noisy_value`. |
| `generate_datasets.py` | Generator. Deterministic (fixed seed). Needs only numpy + pandas. Run `python3 generate_datasets.py` to rebuild. |

## Canonical target schema

`transaction_id, end_to_end_id, message_id, created_at, booking_date, value_date, direction, amount, currency, fx_rate, amount_base_ccy, fee_amount, debtor_name, debtor_account, debtor_bank_bic, debtor_bank_code, debtor_country, creditor_name, creditor_account, creditor_bank_bic, creditor_bank_code, creditor_country, payment_scheme, channel, remittance_info, purpose_code, charge_bearer, status, status_reason, customer_id, balance_after, confirmation_of_payee`

Descriptions are in `CANONICAL` in the generator.

## Mapping challenges built in

- **Abbreviated, multilingual and jargon names**: `Whrg`→currency, `Valuta`→value_date, `Entgelt`→fee, `KdNr`/`CIF`/`customer_number`→customer_id, `PmtTpInf`/`payment_type`/`Rail`→payment_scheme, `UETR`/`EndToEndId`/`end_to_end_ref`→end_to_end_id.
- **Party roles named differently**: Dbtr/Cdtr, payer/payee, and Ordering/Beneficiary.
- **Split fields**: ds2 has `created_date` + `created_time` → created_at.
- **Same concept, different identifier types**: IBAN, UK sort code + account number, US ABA + local account, and a mixed IBAN-or-local column (`Bene Acct / IBAN`).
- **Columns that should not be mapped**: `Mandant`, `ExportLauf`, `device_id`, `source_file`, `Branch Code`, `Ops User`, `Batch #`.
- **Direction semantics**: in ds3, `Dr/Cr` decides whether the bank's customer (`CIF`) is the debtor or the creditor.

## Noise and missingness injected

| Category | Examples |
|---|---|
| Structural missingness | BIC left out of SEPA payments (IBAN-only), ABA empty for non-US banks, charges/UETR empty on domestic rails, reject reason only on failed payments, CoP only on eligible FPS/CHAPS, FX rate blank / `1` for USD |
| Random missingness | Several null tokens: `""`, `N/A`, `NULL`, `null`, `n/a`, `-`, `NONE`, `?`. Plus `NOTPROVIDED` as a real ISO end-to-end placeholder |
| Text | Mixed case, leading/trailing whitespace, typos, mojibake (`MÃ¼ller`), double spaces, legal-suffix variants, names truncated to 20 chars, address appended to the name, `;` and newlines inside free text |
| Identifiers | IBANs with spaces or lowercase, invalid IBAN checksums, sort codes as `12-34-56` / `123456` / `12 34 56`, leading zeros stripped, account numbers in scientific notation, 8- vs 11-character and lowercase BICs, UUIDs in different case or without hyphens, customer IDs padded with zeros |
| Amounts | Mixed decimal and thousands separators, currency symbols (`£`, `$`), `(1,234.00)` negatives, sign errors, a signed amount alongside a Dr/Cr indicator, placeholder or test amounts (`0.00`, `0.01`, `999999999,99`), a base amount ×100 by mistake, inverted FX rates, inconsistent decimal places |
| Dates | Several formats in one column, ambiguous US-style MM/DD in a DD/MM column, Excel serial dates, placeholders (`1900-01-01`, `9999-12-31`, `00000000`, epoch), impossible dates (`2026-02-30`), different time precision |
| Categories | Synonyms and codes for the same status/scheme/channel (`SETTLED`/`ACSC`/`Completed`/`POSTED`, `FPS`/`SIP`/`Faster Payment`), countries as ISO2, ISO3 or full names |
| Records | Exact duplicate rows (double export), near-duplicate resubmissions (new ID, seconds later), test/dummy customers |

## Realism of the underlying data

- Recurring customers and payees follow a Zipf distribution. Customers are retail and business, with category mixes per segment (P2P, rent, utilities, salaries, supplier invoices, tax, intercompany, and so on).
- Salaries cluster at month end and rent at the start of the month. Activity is lighter on weekends and follows intraday patterns.
- Settlement dates follow each rail's rules: instant / FPS / RTP / Fedwire same day, SCT D+1, BACS D+2, SWIFT D+0–2, with cut-off times.
- Remittance info follows scheme conventions: FPS/BACS capped at 18 upper-case characters, SWIFT `/INV/` and `/RFB/`, ACH `CCD`/`PPD`/`CTX`.
- Reject and return reasons use ISO 20022 codes (AC01, AC04, AM04 …). The UK running balance is consistent with rejections for insufficient funds.
