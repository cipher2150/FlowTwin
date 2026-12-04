# Sample data dictionary

All files are **synthetic** and produced by [`scripts/generate_sample_data.py`](../scripts/generate_sample_data.py)
with a fixed seed (`42`). Re-running it gives byte-identical CSV and JSON files. In the XES file only the order of the
three `<extension>` header lines may change (pm4py writes them from a set); the events are identical.
Timestamps respect working hours: Monday–Friday, 09:00–18:00.

## Files

| File | Rows | Cases | Period | Purpose |
|---|---:|---:|---|---|
| `purchase_to_pay.csv` | 20,869 | 2,000 | Jan 2024 – Mar 2025 | Main demo log (Purchase-to-Pay) |
| `purchase_to_pay.xes` | 20,854 events | 2,000 | same | The same log in IEEE XES format (cleaned, without the dirty rows) |
| `purchase_to_pay_open_cases.csv` | 1,048 | 200 | Jan – Mar 2025 | In-flight P2P cases (no end activity yet), used by **Predictions** |
| `order_to_cash.csv` | 12,464 | 1,500 | Jan 2024 – Mar 2025 | Order-to-Cash log |
| `invoice_processing.csv` | 6,173 | 1,000 | Jan 2024 – Jan 2025 | Small, simple log for a quick demo |
| `reference_models/*.json` | – | – | – | Ideal process (happy path + allowed variants) and business rules per dataset |

## Columns

| Column | Type | Meaning |
|---|---|---|
| `case_id` | string | One purchase order / sales order / invoice (`PO-…`, `SO-…`, `INV-…`) |
| `activity` | string | The process step that was completed |
| `timestamp` | datetime | When the step was completed (`YYYY-MM-DD HH:MM:SS`) |
| `resource` | string | Person, team or bot that did the step (a few are blank on purpose) |
| `department` | string | Requesting department (P2P), sales channel (O2C) or cost centre (invoices) |
| `vendor` | string | Supplier (P2P `V-1xx`, invoices `S-5xx`); for O2C the shipping **carrier** (`C-2xx`) |
| `region` | string | North / South / East / West |
| `order_value` | float | Order or invoice amount in ₹ |
| `sla_days` | int | Target end-to-end time in calendar days (P2P 30, O2C 27, invoices 10) |

`department`, `vendor`, `region`, `order_value` and `sla_days` are case attributes, so they are the same on every row of a case.

## Injected patterns (and why)

Each pattern is built in on purpose so the analysis finds real signal, not noise.

| Pattern | Purchase-to-Pay | Why it's there |
|---|---|---|
| Happy path dominates | ~63% of cases follow the 10-step path; 35 variants in total | Variants and long-tail analysis |
| Rework loop | 14% (30% for slow vendors) get *Change Price* / *Change Quantity* after *Approve PO*, then a re-approval (+2–4 days) | Rework detection, ML feature |
| Bottleneck approver | *Suresh Patel* handles 35% of *Approve Payment* and waits ~6 business days vs ~1.5 for colleagues | Resource bottleneck, red edge on the map |
| Compliance violations | 3% skip *Record Goods Receipt*, 2% are paid before *Match Invoice*, 1% skip *Approve PO*, 8% of orders over ₹5L skip *Senior Approval* | Conformance and business rules |
| Value-based approval | Orders above ₹5L (~11%) need *Senior Approval* (~4 business days) | Slower high-value cases |
| Slow segments | Region **East** has 2x delivery lead time; vendors **V-104** and **V-117** have 2x lead time | Segment insights, SHAP reasons |
| Seasonality | 1.8x volume in the last 5 business days of a month (2.6x at quarter-end); waits there are 1.4x (1.7x) longer | Month-end insight, cases-over-time chart |
| Tolerated variation | 11% receive the invoice before the goods | Order deviations that are not rule breaks |
| SLA breaches | ~24% of cases exceed 30 days, driven by the patterns above | Gives the breach model real signal |
| Dirty rows | 25 blank resources, 15 duplicated events | Exercised by the loader's cleaning step |

**Order-to-Cash:** slow credit analyst (*Farhan Ali*), slow carrier `C-204`, slower region South, Wholesale customers
pay ~12 vs ~7 business days, 12% order-change rework, 8% delivery-date changes, 3% shipped without credit check,
2% invoiced before shipping, ~23% SLA breach.

**Invoice processing:** the *Operations* department approves slowly (department-level bottleneck), supplier `S-507`
triggers frequent *Request Clarification* loops, 4% paid without approval, ~23% SLA breach.
