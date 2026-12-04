"""Train the pre-trained demo models for the bundled sample logs into models/.

Usage:  python scripts/train_demo_models.py   (run after generate_sample_data.py)
The app loads models/<sample>.joblib so the Predictions tab is instant for the demo data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import SAMPLES, settings  # noqa: E402
from app.services import kpis, loader, prediction  # noqa: E402


def main() -> None:
    settings.models_dir.mkdir(exist_ok=True)
    for key, sample in SAMPLES.items():
        if "model" in sample:  # alias of another sample (e.g. the XES copy of P2P)
            continue
        df, _ = loader.load_log(settings.data_dir / sample["file"])
        model = prediction.train(df, kpis.case_table(df)[0], source=f"demo model, {sample['file']}")
        joblib.dump(model, settings.models_dir / f"{key}.joblib", compress=3)
        print(f"{key}: {model['metrics']}")


if __name__ == "__main__":
    main()
