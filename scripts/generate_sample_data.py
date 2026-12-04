"""Generate reproducible synthetic event logs with deliberate, discoverable patterns.

Usage:  python scripts/generate_sample_data.py

Writes into data/:
  purchase_to_pay.csv / .xes, purchase_to_pay_open_cases.csv,
  order_to_cash.csv, invoice_processing.csv, reference_models/*.json

Every pattern (bottlenecks, rework, violations, seasonality, slow vendors/regions)
is injected on purpose so the app has something real to find. See data/README.md.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
WORK_START, WORK_END = 9, 18
DAY_HOURS = WORK_END - WORK_START
CASE_ATTRS = ["department", "vendor", "region", "order_value", "sla_days"]
COLUMNS = ["case_id", "activity", "timestamp", "resource", *CASE_ATTRS]
HIGH_VALUE = 500_000  # ₹5 lakh


# ---------------------------------------------------------------- calendar
def to_work_time(ts: datetime) -> datetime:
    """Move ts forward to the next moment inside working hours (Mon-Fri 09:00-18:00)."""
    if ts.hour >= WORK_END:
        ts = (ts + timedelta(days=1)).replace(hour=WORK_START, minute=0, second=0, microsecond=0)
    elif ts.hour < WORK_START:
        ts = ts.replace(hour=WORK_START, minute=0, second=0, microsecond=0)
    while ts.weekday() >= 5:
        ts = (ts + timedelta(days=1)).replace(hour=WORK_START, minute=0, second=0, microsecond=0)
    return ts


def add_work_hours(ts: datetime, hours: float) -> datetime:
    """Advance ts by a number of working hours, skipping nights and weekends."""
    ts = to_work_time(ts)
    while True:
        day_end = ts.replace(hour=WORK_END, minute=0, second=0, microsecond=0)
        available = (day_end - ts).total_seconds() / 3600
        if hours <= available:
            return ts + timedelta(hours=hours)
        hours -= available
        ts = to_work_time(day_end)


def case_starts(rng: np.random.Generator, n: int, start: str, end: str) -> list[tuple[datetime, float]]:
    """Sample n case start times with month-end and quarter-end volume spikes.

    Returns (start time, congestion multiplier) pairs; congestion slows every wait in the case.
    """
    days = pd.bdate_range(start, end)
    month_end = np.asarray(days.day > days.days_in_month - 5)
    quarter_end = month_end & np.asarray(days.month.isin([3, 6, 9, 12]))
    weights = np.where(quarter_end, 2.6, np.where(month_end, 1.8, 1.0))
    picks = np.sort(rng.choice(len(days), size=n, p=weights / weights.sum()))
    out = []
    for i in picks:
        ts = days[i].to_pydatetime() + timedelta(hours=WORK_START + rng.uniform(0, DAY_HOURS))
        out.append((ts, 1.7 if quarter_end[i] else 1.4 if month_end[i] else 1.0))
    return out


class CaseBuilder:
    """Accumulates the events of one case; waits are gamma-distributed business days."""

    def __init__(self, rng: np.random.Generator, case_id: str, start: datetime, congestion: float):
        self.rng, self.case_id, self.ts, self.congestion = rng, case_id, start, congestion
        self.events: list[tuple[str, str, datetime, str]] = []

    def step(self, activity: str, resource: str, wait_days: float, congested: bool = True) -> None:
        mean_hours = wait_days * DAY_HOURS * (self.congestion if congested else 1.0)
        hours = self.rng.gamma(2.0, mean_hours / 2.0) if mean_hours > 0 else 0.0
        self.ts = add_work_hours(self.ts, hours)
        self.events.append((self.case_id, activity, self.ts, resource))


def pick(rng: np.random.Generator, items: list[str], p: list[float] | None = None) -> str:
    return str(rng.choice(items, p=p))


def order_value(rng: np.random.Generator, mu: float, sigma: float = 1.1) -> float:
    return float(np.clip(round(np.exp(rng.normal(mu, sigma)), -2), 5_000, 5_000_000))


# ---------------------------------------------------------------- purchase-to-pay
P2P_HAPPY = [
    "Create Purchase Requisition", "Approve Requisition", "Create Purchase Order", "Approve PO",
    "Send PO to Vendor", "Record Goods Receipt", "Receive Invoice", "Match Invoice",
    "Approve Payment", "Pay Invoice",
]
P2P_DEPTS = ["IT", "Operations", "Marketing", "Facilities", "R&D"]
P2P_REQUESTERS = {d: [f"{d} Requester {i}" for i in (1, 2, 3)] for d in P2P_DEPTS}
P2P_MANAGERS = {"IT": "Nikhil Rao", "Operations": "Fatima Sheikh", "Marketing": "Rhea Kapoor",
                "Facilities": "Gopal Iyer", "R&D": "Tanvi Joshi"}
BUYERS = ["Asha Menon", "Karan Shah", "Neha Gupta", "Arjun Das"]
AP_CLERKS = ["Divya Pillai", "Rohit Jain", "Sana Qureshi"]
PAY_APPROVERS = ["Suresh Patel", "Kavya Reddy", "Imran Khan", "Pooja Bhat"]
BOTTLENECK_APPROVER = "Suresh Patel"
TREASURY = ["Anil Kumar", "Maria D'Souza"]
REGIONS = ["North", "South", "West", "East"]
P2P_VENDORS = [f"V-{n}" for n in range(101, 131)]
SLOW_VENDORS = {"V-104", "V-117"}


def p2p_case(rng: np.random.Generator, case_id: str, start: datetime, congestion: float) -> tuple[list, dict]:
    dept = pick(rng, P2P_DEPTS)
    region = pick(rng, REGIONS, [0.3, 0.25, 0.25, 0.2])
    vendor = pick(rng, P2P_VENDORS)
    value = order_value(rng, 11.8)
    attrs = {"department": dept, "vendor": vendor, "region": region, "order_value": value, "sla_days": 30}
    requester, manager, buyer = pick(rng, P2P_REQUESTERS[dept]), P2P_MANAGERS[dept], pick(rng, BUYERS)
    c = CaseBuilder(rng, case_id, start, congestion)

    c.step("Create Purchase Requisition", requester, 0)
    c.step("Approve Requisition", manager, 0.5)
    if rng.random() < 0.03:  # requisition sent back
        c.step("Change Requisition", requester, 1.0)
        c.step("Approve Requisition", manager, 0.5)
    c.step("Create Purchase Order", buyer, 1.0)
    if rng.random() > 0.01:  # 1%: PO never approved (violation)
        c.step("Approve PO", manager, 0.6)
    if value > HIGH_VALUE and rng.random() > 0.08:  # 8% of big orders skip senior approval (violation)
        c.step("Senior Approval", "Leela Iyer (CPO)", 4.0)
    if rng.random() < (0.30 if vendor in SLOW_VENDORS else 0.14):  # rework loop: +2-4 days
        c.step(pick(rng, ["Change Price", "Change Quantity"], [0.6, 0.4]), buyer, 1.2)
        c.step("Approve PO", manager, 1.5)
    c.step("Send PO to Vendor", buyer, 0.4)

    lead_time = 5.0 * (2.0 if vendor in SLOW_VENDORS else 1.0) * (2.0 if region == "East" else 1.0)
    stores, clerk = f"Stores {region}", pick(rng, AP_CLERKS)
    skip_gr = rng.random() < 0.03  # violation: paid without goods receipt
    if not skip_gr and rng.random() < 0.11:  # invoice arrives before the goods (common, tolerated)
        c.step("Receive Invoice", clerk, lead_time * 0.8, congested=False)
        c.step("Record Goods Receipt", stores, 1.0, congested=False)
    else:
        if not skip_gr:
            c.step("Record Goods Receipt", stores, lead_time, congested=False)
        c.step("Receive Invoice", clerk, 2.0 + (lead_time if skip_gr else 0.0), congested=False)

    approver = pick(rng, PAY_APPROVERS, [0.35, 0.22, 0.22, 0.21])
    approve_wait = 6.0 if approver == BOTTLENECK_APPROVER else 1.5
    treasurer = pick(rng, TREASURY)
    if not skip_gr and rng.random() < 0.02:  # violation: paid before the 3-way match
        c.step("Approve Payment", approver, approve_wait)
        c.step("Pay Invoice", treasurer, 1.0)
        c.step("Match Invoice", clerk, 1.0)
    else:
        c.step("Match Invoice", clerk, 1.0)
        c.step("Approve Payment", approver, approve_wait)
        c.step("Pay Invoice", treasurer, 1.0)
    return c.events, attrs


# ---------------------------------------------------------------- order-to-cash
O2C_HAPPY = ["Receive Order", "Credit Check", "Confirm Order", "Pick", "Pack", "Ship",
             "Invoice Customer", "Receive Payment"]
O2C_CHANNELS = ["Retail", "Wholesale", "E-commerce"]
CARRIERS = [f"C-{n}" for n in range(201, 207)]
SLOW_CARRIER = "C-204"
CREDIT_ANALYSTS = ["Farhan Ali", "Meera Krishnan", "Joseph Thomas"]
SLOW_ANALYST = "Farhan Ali"


def o2c_case(rng: np.random.Generator, case_id: str, start: datetime, congestion: float) -> tuple[list, dict]:
    channel = pick(rng, O2C_CHANNELS, [0.4, 0.3, 0.3])
    region = pick(rng, REGIONS, [0.25, 0.25, 0.3, 0.2])
    carrier = pick(rng, CARRIERS)
    value = order_value(rng, 11.2)
    attrs = {"department": channel, "vendor": carrier, "region": region, "order_value": value, "sla_days": 27}
    rep = f"{channel} Sales Rep {rng.integers(1, 4)}"
    analyst = pick(rng, CREDIT_ANALYSTS, [0.4, 0.3, 0.3])
    warehouse = f"Warehouse {region}"
    c = CaseBuilder(rng, case_id, start, congestion)

    c.step("Receive Order", rep, 0)
    skip_credit = rng.random() < 0.03  # violation: shipped without a credit check
    if not skip_credit:
        c.step("Credit Check", analyst, 3.0 if analyst == SLOW_ANALYST else 0.5)
        if value > HIGH_VALUE:
            c.step("Manager Credit Approval", "Credit Manager", 2.0)
    c.step("Confirm Order", rep, 0.5)
    if rng.random() < 0.12:  # rework: customer changes the order
        c.step("Update Order", rep, 1.5)
        c.step("Confirm Order", rep, 0.5)
    if rng.random() < 0.08:  # customer asks for a later delivery
        c.step("Change Delivery Date", rep, 1.0)
    c.step("Pick", warehouse, 1.0)
    c.step("Pack", warehouse, 0.3)
    ship_wait = (2.5 if carrier == SLOW_CARRIER else 0.5) * (1.6 if region == "South" else 1.0)
    if rng.random() < 0.02:  # violation: invoiced before shipping
        c.step("Invoice Customer", "Billing Team", 0.3)
        c.step("Ship", carrier, ship_wait, congested=False)
    else:
        c.step("Ship", carrier, ship_wait, congested=False)
        c.step("Invoice Customer", "Billing Team", 1.0)
    c.step("Receive Payment", "Cash Application", 12.0 if channel == "Wholesale" else 7.0, congested=False)
    return c.events, attrs


# ---------------------------------------------------------------- invoice processing
INV_HAPPY = ["Receive Invoice", "Scan Invoice", "Validate Invoice", "Approve Invoice",
             "Post Invoice", "Pay Invoice"]
INV_DEPTS = ["Finance", "Operations", "IT", "HR"]
SUPPLIERS = [f"S-{n}" for n in range(501, 521)]
SLOW_SUPPLIER = "S-507"


def invoice_case(rng: np.random.Generator, case_id: str, start: datetime, congestion: float) -> tuple[list, dict]:
    dept = pick(rng, INV_DEPTS, [0.25, 0.35, 0.2, 0.2])
    region = pick(rng, REGIONS)
    supplier = pick(rng, SUPPLIERS)
    value = order_value(rng, 10.8)
    attrs = {"department": dept, "vendor": supplier, "region": region, "order_value": value, "sla_days": 10}
    clerk = pick(rng, ["AP Clerk 1", "AP Clerk 2", "AP Clerk 3"])
    c = CaseBuilder(rng, case_id, start, congestion)

    c.step("Receive Invoice", "Mailroom", 0)
    c.step("Scan Invoice", "OCR Bot", 0.2, congested=False)
    c.step("Validate Invoice", clerk, 0.5)
    if rng.random() < (0.35 if supplier == SLOW_SUPPLIER else 0.09):  # rework: unclear invoice
        c.step("Request Clarification", clerk, 0.5)
        c.step("Validate Invoice", clerk, 2.0)
    if rng.random() > 0.04:  # 4%: paid without approval (violation)
        c.step("Approve Invoice", f"{dept} Approver", 3.5 if dept == "Operations" else 1.0)
        if value > HIGH_VALUE:
            c.step("Second Approval", "Finance Controller", 1.5)
    c.step("Post Invoice", clerk, 0.5)
    c.step("Pay Invoice", "Payment Run", 1.5)
    return c.events, attrs


# ---------------------------------------------------------------- assembly
CaseFn = Callable[[np.random.Generator, str, datetime, float], tuple[list, dict]]


def build_log(rng: np.random.Generator, case_fn: CaseFn, n: int, prefix: str,
              start: str = "2024-01-01", end: str = "2024-12-31", first_id: int = 100001) -> pd.DataFrame:
    rows = []
    for i, (ts, congestion) in enumerate(case_starts(rng, n, start, end)):
        events, attrs = case_fn(rng, f"{prefix}-{first_id + i}", ts, congestion)
        rows += [{"case_id": e[0], "activity": e[1], "timestamp": e[2], "resource": e[3], **attrs} for e in events]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.floor("min")
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def add_dirty_rows(rng: np.random.Generator, df: pd.DataFrame, n_missing: int, n_dupes: int) -> pd.DataFrame:
    """Blank some resources and duplicate some events, for the loader's cleaning step to fix."""
    df = df.copy()
    df.loc[rng.choice(df.index, n_missing, replace=False), "resource"] = None
    dupes = df.loc[rng.choice(df.index, n_dupes, replace=False)]
    return pd.concat([df, dupes]).sort_values("timestamp", kind="stable").reset_index(drop=True)


def open_cases(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """In-flight P2P cases: full traces cut at a random point before the end activity."""
    df = build_log(rng, p2p_case, n, "PO", start="2025-01-02", end="2025-02-14", first_id=900001)
    keep = []
    for _, case in df.groupby("case_id", sort=False):
        keep.append(case.iloc[: rng.integers(1, len(case))])
    return pd.concat(keep).sort_values("timestamp", kind="stable").reset_index(drop=True)


def write_xes(df: pd.DataFrame, path: Path) -> None:
    import pm4py  # imported lazily: slow import, only needed here

    xdf = df.rename(columns={"case_id": "case:concept:name", "activity": "concept:name",
                             "timestamp": "time:timestamp", "resource": "org:resource",
                             **{c: f"case:{c}" for c in CASE_ATTRS}})
    pm4py.write_xes(xdf, str(path), case_id_key="case:concept:name")


def reference_model(dataset: str, name: str, happy: list[str], optional: dict[str, str], rules: list[dict]) -> dict:
    """optional maps an extra allowed activity to the step it follows (e.g. Senior Approval after Approve PO)."""
    allowed = [happy]
    for act, after in optional.items():
        path = list(happy)
        path.insert(path.index(after) + 1, act)
        allowed.append(path)
    return {"dataset": dataset, "name": name, "happy_path": happy, "allowed_paths": allowed, "rules": rules}


REFERENCE_MODELS = [
    reference_model("purchase_to_pay", "Purchase-to-Pay", P2P_HAPPY, {"Senior Approval": "Approve PO"}, [
        {"id": "R1", "type": "mandatory", "activity": "Approve PO",
         "description": "Every purchase order must be approved"},
        {"id": "R2", "type": "precedence", "first": "Record Goods Receipt", "then": "Pay Invoice",
         "description": "Goods must be received before the invoice is paid"},
        {"id": "R3", "type": "precedence", "first": "Match Invoice", "then": "Pay Invoice",
         "description": "The 3-way match must happen before payment"},
        {"id": "R4", "type": "value_approval", "activity": "Senior Approval", "min_order_value": HIGH_VALUE,
         "description": "Orders above ₹5L need senior approval"},
    ]),
    reference_model("order_to_cash", "Order-to-Cash", O2C_HAPPY, {"Manager Credit Approval": "Credit Check"}, [
        {"id": "R1", "type": "mandatory", "activity": "Credit Check",
         "description": "Every order must pass a credit check"},
        {"id": "R2", "type": "precedence", "first": "Credit Check", "then": "Ship",
         "description": "Credit must be checked before shipping"},
        {"id": "R3", "type": "precedence", "first": "Ship", "then": "Invoice Customer",
         "description": "Customers are invoiced only after shipping"},
        {"id": "R4", "type": "value_approval", "activity": "Manager Credit Approval",
         "min_order_value": HIGH_VALUE, "description": "Orders above ₹5L need manager credit approval"},
    ]),
    reference_model("invoice_processing", "Invoice Processing", INV_HAPPY, {"Second Approval": "Approve Invoice"}, [
        {"id": "R1", "type": "mandatory", "activity": "Approve Invoice",
         "description": "Every invoice must be approved"},
        {"id": "R2", "type": "precedence", "first": "Approve Invoice", "then": "Pay Invoice",
         "description": "Invoices are paid only after approval"},
        {"id": "R3", "type": "value_approval", "activity": "Second Approval", "min_order_value": HIGH_VALUE,
         "description": "Invoices above ₹5L need a second approval"},
    ]),
]


def main() -> None:
    rng = np.random.default_rng(SEED)
    (DATA_DIR / "reference_models").mkdir(parents=True, exist_ok=True)

    p2p = build_log(rng, p2p_case, 2000, "PO")
    add_dirty_rows(rng, p2p, 25, 15).to_csv(DATA_DIR / "purchase_to_pay.csv", index=False)
    write_xes(p2p, DATA_DIR / "purchase_to_pay.xes")
    open_cases(rng, 200).to_csv(DATA_DIR / "purchase_to_pay_open_cases.csv", index=False)
    o2c = build_log(rng, o2c_case, 1500, "SO", first_id=500001)
    add_dirty_rows(rng, o2c, 15, 10).to_csv(DATA_DIR / "order_to_cash.csv", index=False)
    inv = build_log(rng, invoice_case, 1000, "INV", first_id=700001)
    add_dirty_rows(rng, inv, 8, 6).to_csv(DATA_DIR / "invoice_processing.csv", index=False)

    for ref in REFERENCE_MODELS:
        path = DATA_DIR / "reference_models" / f"{ref['dataset']}.json"
        path.write_text(json.dumps(ref, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote sample data to {DATA_DIR}")


if __name__ == "__main__":
    main()
