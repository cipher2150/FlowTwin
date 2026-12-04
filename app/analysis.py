"""Session-cached access to every analysis result: each is computed at most once per loaded log."""

from __future__ import annotations

import logging

import pandas as pd

from app.config import SAMPLES, settings
from app.services import conformance, discovery, insights, kpis, simulation, variants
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


def sim_params(s: Session) -> simulation.SimParams:
    return s.memo("sim_params", lambda: simulation.learn(s.df, cases(s)))


def baseline(s: Session) -> dict:
    return s.memo("baseline", lambda: simulation.simulate(sim_params(s)))
