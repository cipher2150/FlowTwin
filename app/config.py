"""Application settings, overridable with environment variables (e.g. SESSION_TTL_SECONDS=600)."""

import tempfile
from pathlib import Path

from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    session_ttl_seconds: int = 1800
    cleanup_interval_seconds: int = 60
    max_upload_mb: int = 50
    max_sessions: int = 200
    # Set true behind HTTPS when the app is embedded in an iframe (e.g. the Hugging Face Spaces page).
    cookie_secure: bool = False
    data_dir: Path = BASE_DIR / "data"
    models_dir: Path = BASE_DIR / "models"
    temp_root: Path = Path(tempfile.gettempdir()) / "flowtwin"


settings = Settings()

# Bundled demo datasets: key -> files and a one-line pitch shown on the landing page.
SAMPLES: dict[str, dict] = {
    "purchase_to_pay": {
        "title": "Purchase-to-Pay",
        "file": "purchase_to_pay.csv",
        "open_cases": "purchase_to_pay_open_cases.csv",
        "description": "2,000 purchase orders: approval bottleneck, price rework, maverick buying.",
    },
    "purchase_to_pay_xes": {
        "title": "Purchase-to-Pay (XES)",
        "file": "purchase_to_pay.xes",
        "reference": "purchase_to_pay",
        "model": "purchase_to_pay",
        "open_cases": "purchase_to_pay_open_cases.csv",
        "description": "Same P2P log in the IEEE XES standard format.",
    },
    "order_to_cash": {
        "title": "Order-to-Cash",
        "file": "order_to_cash.csv",
        "description": "1,500 sales orders: slow credit checks, a late carrier, payment delays.",
    },
    "invoice_processing": {
        "title": "Invoice Processing",
        "file": "invoice_processing.csv",
        "description": "1,000 supplier invoices: a small, simple log for a quick demo.",
    },
}
