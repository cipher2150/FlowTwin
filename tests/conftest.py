import warnings
from pathlib import Path

import pandas as pd
import pytest

from app.services import kpis, loader

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def p2p() -> pd.DataFrame:
    return loader.load_log(DATA / "purchase_to_pay.csv")[0]


@pytest.fixture(scope="session")
def p2p_cases(p2p) -> pd.DataFrame:
    return kpis.case_table(p2p)[0]


def tiny_log(n_cases: int = 3, path: tuple[str, ...] = ("Register", "Check", "Close")) -> pd.DataFrame:
    """A small single-variant log with non-standard column names, as a user might upload it."""
    rows = [{"Order ID": f"C{c}", "Step": a, "When": f"2024-03-{c + 1:02d} {9 + i}:00", "User": "ann"}
            for c in range(n_cases) for i, a in enumerate(path)]
    return pd.DataFrame(rows)
