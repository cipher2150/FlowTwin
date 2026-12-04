"""Read CSV/XES event logs, guess the column mapping, validate and clean the data."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

ROLES = ("case_id", "activity", "timestamp", "resource")
REQUIRED = ("case_id", "activity", "timestamp")
LABELS = {"case_id": "case ID", "activity": "activity", "timestamp": "timestamp", "resource": "resource"}
ALLOWED_SUFFIXES = (".csv", ".xes")
# Column-name hints per role, most specific first.
HINTS = {
    "case_id": ("case_id", "caseid", "case", "case:concept:name", "order_id", "ticket_id", "po_number", "id"),
    "activity": ("activity", "concept:name", "activity_name", "event", "task", "step", "action", "status"),
    "timestamp": ("timestamp", "time:timestamp", "event_time", "datetime", "time", "date", "end_time", "start_time"),
    "resource": ("resource", "org:resource", "user", "performer", "owner", "employee", "agent", "assignee"),
}
XES_COLUMNS = {"case:concept:name": "case_id", "concept:name": "activity",
               "time:timestamp": "timestamp", "org:resource": "resource"}


class LogError(ValueError):
    """A problem with the user's file, phrased so it can be shown to them as-is."""


def read_event_file(path: Path) -> pd.DataFrame:
    """Parse a .csv or .xes file into a raw DataFrame (columns not yet mapped)."""
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise LogError("Please upload a .csv or .xes event log.")
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, encoding_errors="replace")
            if df.shape[1] == 1:  # probably not comma-separated: let pandas sniff ; or tab
                df = pd.read_csv(path, sep=None, engine="python", encoding_errors="replace")
        else:
            import pm4py  # slow import, only needed for XES

            df = pm4py.read_xes(str(path))
            if "lifecycle:transition" in df.columns and df["lifecycle:transition"].eq("complete").any():
                df = df[df["lifecycle:transition"].eq("complete")]
            df = df.rename(columns=XES_COLUMNS)
            df.columns = [c.removeprefix("case:") for c in df.columns]
    except LogError:
        raise
    except Exception as exc:  # parser errors vary widely; the user just needs to know the file is unreadable
        log.warning("Could not parse %s: %s", path.name, exc)
        raise LogError(f"We couldn't read this {suffix[1:].upper()} file. Is it a valid, uncorrupted event log?") from exc
    if df.empty:
        raise LogError("The file has no rows.")
    return df.reset_index(drop=True)


def _norm(name: str) -> str:
    return re.sub(r"[\s\-.]+", "_", str(name).strip().lower())


def guess_mapping(df: pd.DataFrame) -> dict[str, str | None]:
    """Guess which column plays each role, from column names (and date parsing for timestamps)."""
    names = {_norm(c): c for c in df.columns}
    mapping: dict[str, str | None] = {}
    used: set[str] = set()
    for role in ROLES:
        found = next((names[h] for h in HINTS[role] if h in names and names[h] not in used), None)
        if found is None:  # fall back to substring match, e.g. "Purchase Order ID"
            found = next((orig for norm, orig in names.items() if orig not in used
                          and any(h in norm for h in HINTS[role][:3])), None)
        if found is None and role == "timestamp":
            found = next((c for c in df.columns if c not in used and not pd.api.types.is_numeric_dtype(df[c])
                          and parse_timestamps(df[c].head(50)).notna().mean() > 0.9), None)
        mapping[role] = found
        if found:
            used.add(found)
    return mapping


def parse_timestamps(values: pd.Series) -> pd.Series:
    """Parse dates leniently; timezone-aware values are converted to naive UTC."""
    ts = pd.to_datetime(values, errors="coerce", utc=True)
    if ts.isna().mean() > 0.1:  # several formats in one column
        ts = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    return ts.dt.tz_convert(None)


def apply_mapping(raw: pd.DataFrame, mapping: dict[str, str | None]) -> tuple[pd.DataFrame, dict]:
    """Rename mapped columns to canonical names, clean the log and summarise its quality.

    Cleaning: drop rows without case/activity/timestamp, fill missing resources with "Unknown",
    drop exact duplicate events, sort by case and time.
    """
    for role in REQUIRED:
        if not mapping.get(role):
            raise LogError(f"We couldn't find a {LABELS[role]} column. Please choose one below.")
    chosen = {role: col for role, col in mapping.items() if col}
    if len(set(chosen.values())) < len(chosen):
        raise LogError("Each role needs its own column: the same column is selected twice.")
    if missing := [c for c in chosen.values() if c not in raw.columns]:
        raise LogError(f"Column '{missing[0]}' is not in the file.")

    # Drop unmapped columns that would clash with a canonical name after renaming.
    clashes = [r for r in ROLES if r in raw.columns and chosen.get(r) != r]
    df = raw.drop(columns=clashes).rename(columns={col: role for role, col in chosen.items()})
    rows_in = len(df)
    missing_values = {str(c): int(n) for c, n in raw.isna().sum().items() if n}

    df["timestamp"] = parse_timestamps(df["timestamp"])
    if df["timestamp"].isna().mean() > 0.5:
        raise LogError(f"Column '{chosen['timestamp']}' doesn't look like dates. Please choose the timestamp column below.")
    df = df.dropna(subset=["case_id", "activity", "timestamp"])
    df["case_id"] = df["case_id"].astype(str).str.strip()
    df["activity"] = df["activity"].astype(str).str.strip()
    if "resource" not in df.columns:
        df["resource"] = "Unknown"
    resources_filled = int(df["resource"].isna().sum())
    df["resource"] = df["resource"].fillna("Unknown").astype(str)
    before = len(df)
    df = df.drop_duplicates()
    duplicates = before - len(df)
    df = df.sort_values(["case_id", "timestamp"], kind="stable").reset_index(drop=True)

    if df["case_id"].nunique() < 2:
        raise LogError("We need at least 2 cases to analyse a process. Is the case ID column right?")
    quality = {
        "rows": rows_in,
        "events": len(df),
        "cases": int(df["case_id"].nunique()),
        "activities": int(df["activity"].nunique()),
        "start": df["timestamp"].min(),
        "end": df["timestamp"].max(),
        "missing_values": missing_values,
        "rows_dropped": rows_in - before,
        "duplicates_removed": duplicates,
        "resources_filled": resources_filled,
    }
    log.info("Loaded log: %s events, %s cases", quality["events"], quality["cases"])
    return df, quality


def load_log(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read a file whose columns already follow the canonical names (the bundled samples)."""
    raw = read_event_file(path)
    return apply_mapping(raw, guess_mapping(raw))
