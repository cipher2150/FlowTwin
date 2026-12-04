"""What-if simulation (the "digital twin"): a SimPy model learned from the event log.

Model, all learned from the log:
- Cases arrive as a Poisson process at the observed rate.
- Routing follows the observed directly-follows probabilities (a Markov chain, loops included).
- Each step takes a duration sampled from the observed hand-off times into that activity.
- Each activity has a team of `people` (distinct resources seen in the log). Each person can work on
  several cases at once; that number comes from Little's law (observed work-in-progress / team size),
  with headroom so the baseline runs at about TARGET_UTILISATION and matches the observed cycle time.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import simpy

from app.services.kpis import END, START, transitions

TARGET_UTILISATION = 0.75
AUTOMATED_DAYS = 15 / 1440  # an automated step takes ~15 minutes
HORIZON_DAYS = 365
WARMUP_SHARE = 0.1


@dataclass
class SimParams:
    arrivals_per_day: float
    first: tuple[list[str], np.ndarray]
    routes: dict[str, tuple[list[str], np.ndarray]]
    durations: dict[str, np.ndarray]
    people: dict[str, int]
    per_person: dict[str, float]
    observed_cycle: float
    max_steps: int


@dataclass
class Scenario:
    people: dict[str, int] = field(default_factory=dict)
    removed: set[str] = field(default_factory=set)
    automated: set[str] = field(default_factory=set)
    arrival_change_pct: float = 0.0


def learn(df: pd.DataFrame, cases: pd.DataFrame) -> SimParams:
    """Estimate arrival rate, routing, durations and capacity from the log."""
    trans = transitions(df)
    span = max((cases["start"].max() - cases["start"].min()).total_seconds() / 86400, 1.0)
    rate = max(len(cases) - 1, 1) / span

    def choices(rows: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        counts = rows["target"].value_counts()
        return list(counts.index), (counts / counts.sum()).to_numpy()

    first = choices(trans[trans["source"] == START])
    routes = {src: choices(rows) for src, rows in trans[trans["source"] != START].groupby("source")}
    work = trans[(trans["source"] != START) & (trans["target"] != END)]
    durations = {act: rows["days"].to_numpy() for act, rows in work.groupby("target")}
    people, per_person = {}, {}
    for act, rows in work.groupby("target"):
        team = max(rows.loc[rows["resource"] != "Unknown", "resource"].nunique(), 1)
        wip = rate * (len(rows) / len(cases)) * rows["days"].mean()  # Little's law: L = λ·W
        people[act] = team
        per_person[act] = max(math.ceil(wip / TARGET_UTILISATION), team) / team
    return SimParams(rate, first, routes, durations, people, per_person,
                     float(cases["cycle_days"].mean()), int(cases["events"].max() * 3))


def simulate(params: SimParams, scenario: Scenario | None = None, seed: int = 7,
             horizon: float = HORIZON_DAYS) -> dict:
    """Run one year of arrivals and report cycle time, throughput, waiting and utilisation.

    Common random numbers: case i gets its own random stream, so the baseline and a scenario see the
    same cases with the same routes and durations, and differences come from the change alone.
    """
    sc = scenario or Scenario()
    env = simpy.Environment()
    capacity = {a: max(1, round(sc.people.get(a, params.people[a]) * params.per_person[a])) for a in params.durations}
    teams = {a: simpy.Resource(env, capacity=c) for a, c in capacity.items()}
    busy: dict[str, float] = defaultdict(float)
    done: list[tuple[float, float, float]] = []  # (arrival, cycle, waiting)

    def case(rng: np.random.Generator):
        def pick(options: tuple[list[str], np.ndarray]) -> str:
            return options[0][rng.choice(len(options[0]), p=options[1])]

        arrived, waited = env.now, 0.0
        act = pick(params.first)  # the first event marks the arrival itself
        for _ in range(params.max_steps):
            act = pick(params.routes[act]) if act in params.routes else END
            if act == END:
                break
            if act in sc.removed or act not in teams:
                continue
            if act in sc.automated:
                yield env.timeout(AUTOMATED_DAYS)
                continue
            queued = env.now
            with teams[act].request() as req:
                yield req
                waited += env.now - queued
                duration = float(rng.choice(params.durations[act]))
                busy[act] += duration
                yield env.timeout(duration)
        done.append((arrived, env.now - arrived, waited))

    def arrivals():
        rng = np.random.default_rng(seed)
        rate = params.arrivals_per_day * (1 + sc.arrival_change_pct / 100)
        for i in range(10**7):
            yield env.timeout(rng.exponential(1) / rate)
            if env.now > horizon:
                return
            env.process(case(np.random.default_rng([seed, i])))

    env.process(arrivals())
    env.run()
    res = pd.DataFrame(done, columns=["arrival", "cycle", "waiting"])
    steady = res[res["arrival"] >= horizon * WARMUP_SHARE]
    finished = (res["arrival"] + res["cycle"]) <= horizon
    return {
        "cases": len(res),
        "avg_cycle": float(steady["cycle"].mean()),
        "p90_cycle": float(steady["cycle"].quantile(0.9)),
        "throughput": float(finished.sum() / horizon),
        "avg_waiting": float(steady["waiting"].mean()),
        "utilisation": {a: busy[a] / (capacity[a] * max(env.now, horizon)) for a in capacity},
        "capacity": capacity,
    }


def compare(base: dict, scen: dict) -> list[dict]:
    """Side-by-side headline metrics with % change (positive = higher)."""
    rows = [("Average cycle time", "avg_cycle", "days", True), ("90th percentile cycle time", "p90_cycle", "days", True),
            ("Throughput", "throughput", "cases/day", False), ("Average queue waiting", "avg_waiting", "days", True)]
    out = []
    for label, key, unit, lower_is_better in rows:
        b, s = base[key], scen[key]
        change = (s - b) / b if b else 0.0
        good = change < 0 if lower_is_better else change > 0
        out.append({"label": label, "unit": unit, "base": b, "scenario": s, "change": change,
                    "tone": "neutral" if abs(change) < 0.01 else "good" if good else "bad"})
    return out
