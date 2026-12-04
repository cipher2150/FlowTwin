"""Session-cached access to every analysis result: each is computed at most once per loaded log."""

from __future__ import annotations

import logging

import joblib
import pandas as pd

from app.config import SAMPLES, settings
from app.services import conformance, discovery, insights, kpis, loader, prediction, simulation, variants
from app.session import Session

log = logging.getLogger(__name__)


def _sample_key(s: Session, field: str) -> str | None:
    return SAMPLES[s.sample].get(field, s.sample) if s.sample else None


def cases(s: Session) -> pd.DataFrame:
    return s.memo("cases", lambda: kpis.case_table(s.df))[0]


def sla_note(s: Session) -> str:
    return s.memo("cases", lambda: kpis.case_table(s.df))[1]


def trans(s: Session) -> pd.DataFrame:
    return s.memo("trans", lambda: kpis.transitions(s.df))


def edges(s: Session) -> pd.DataFrame:
    return s.memo("edges", lambda: kpis.edge_stats(trans(s)))


def variant_table(s: Session) -> pd.DataFrame:
    return s.memo("variants", lambda: variants.variant_table(s.df, cases(s)))


def process_map(s: Session, mode: str, pct: int) -> dict:
    return s.memo(f"map:{mode}:{pct}", lambda: discovery.process_map(s.df, mode, pct))


def reference(s: Session) -> dict:
    def load() -> dict:
        key = _sample_key(s, "reference")
        ref = conformance.load_reference(settings.data_dir / "reference_models" / f"{key}.json") if key else None
        return ref or conformance.derive_reference(s.df)
    return s.memo("reference", load)


def violations(s: Session) -> list[dict]:
    return s.memo("violations", lambda: conformance.rule_violations(s.df, cases(s), reference(s)))


def fitness(s: Session) -> dict:
    return s.memo("fitness", lambda: conformance.fitness(s.df, reference(s)))


def deviations(s: Session) -> list[dict]:
    return s.memo("deviations", lambda: conformance.deviations(s.df, reference(s), fitness(s)["unfit_cases"]))


def insight_list(s: Session) -> list[dict]:
    return s.memo("insights", lambda: insights.generate(s.df, cases(s), violations(s)))


def split(s: Session) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(completed events, open events, sentence saying where the open cases come from)."""
    def compute():
        if s.sample and (file := SAMPLES[s.sample].get("open_cases")):
            open_df, _ = loader.load_log(settings.data_dir / file)
            return s.df, open_df, f"{open_df['case_id'].nunique()} in-progress cases from {file}."
        done, open_df, ends = prediction.split_open_cases(s.df)
        return done, open_df, ("Open cases are the cases whose last step isn't one of the usual end steps "
                               f"({', '.join(ends)}).")
    return s.memo("split", compute)


def model(s: Session) -> dict:
    """The pre-trained demo model for bundled samples, otherwise one trained on this log."""
    def compute() -> dict:
        key = _sample_key(s, "model")
        path = settings.models_dir / f"{key}.joblib" if key else None
        if path and path.exists():
            try:
                return joblib.load(path)
            except Exception:  # e.g. saved with another xgboost version: fall back to training
                log.exception("Could not load %s, training instead", path)
        return train(s)
    return s.memo("model", compute)


def train(s: Session) -> dict:
    done, _, _ = split(s)
    trained = prediction.train(done, kpis.case_table(done)[0], source="this log")
    s.results["model"] = trained
    s.results.pop("scores", None)
    return trained


def scores(s: Session) -> pd.DataFrame | None:
    _, open_df, _ = split(s)
    if open_df.empty:
        return None
    return s.memo("scores", lambda: prediction.score_open_cases(model(s), open_df))


def sim_params(s: Session) -> simulation.SimParams:
    return s.memo("sim_params", lambda: simulation.learn(s.df, cases(s)))


def baseline(s: Session) -> dict:
    return s.memo("baseline", lambda: simulation.simulate(sim_params(s)))
