"""Acceptance test of a lateral flight controller against a model-based baseline.

A controller flies five stress tasks, each a ladder of increasingly severe
conditions. At every level it is compared with a fixed gain-scheduled LQR on the
same scenarios, and the level is *met* if

1. the controller loses control in at most ``max_loss`` of the runs (default: none), and
2. its roll-tracking error is at most ``1 + margin`` times the baseline's, judged on the
   upper end of a one-sided 95 % paired bootstrap interval.

The *tested range* of a task ends at the last level before the first one not met.
Given claims ("this controller may be used up to 40 ms of delay"), the harness
answers PASS only if every level up to each claimed one is met.

    uv run python -m morphjax.bench --controller lpv --margin 0.6
    uv run python -m morphjax.bench --controller results/policies/ppo_dr_seed0.npz \
        --claim delay=40 --claim aileron=0.3 --out report
    uv run python -m morphjax.bench --controller mypackage.control:make

The process exits with 0 if every claim passes (or none was made) and 1 if one fails.
See ``docs/benchmark.md`` for the tasks, the rules, and what a PASS does not mean.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import jax
import numpy as np

import morphjax
from morphjax import pipeline
from morphjax.control import Schedule, lateral_law
from morphjax.design import LatWeights
from morphjax.evaluation import Metrics, batch_rollout, scenario_metrics
from morphjax.pipeline import Setup
from morphjax.rl import PPOConfig, load_params, make_policy_lateral
from morphjax.scenarios import sample_scenario
from morphjax.sim import DT, LateralFn, Scenario

BENCH_VERSION = "0.1"
N_SCENARIOS = 128  # per level
STEPS = 750  # 15 s at 50 Hz
MARGIN = 0.10
CONFIDENCE = 0.95
RESAMPLES = 2000
# The baseline is part of the benchmark, so its weights are fixed here. They are the
# tuned design of results/lqr_weights.json (stable with 60 ms of delay at every design point).
BASELINE_WEIGHTS = LatWeights(phi=0.125, integ=0.03125, beta=0.125, eta_a=4.0, effort=0.03125)
BASELINE = "gs"
MODEL_BASED = ("fixed", "gs", "lpv")


class Task(NamedTuple):
    """One stress ladder: ``levels`` go from the mildest to the most severe condition."""

    label: str
    unit: str
    levels: tuple[float, ...]
    sampler: Callable[[float], dict[str, Any]]  # level -> keyword arguments of sample_scenario
    seed: int


# Every task but "morphing" also steps the symmetric span between far-apart targets.
TASKS: dict[str, Task] = {
    "morphing": Task(
        "Symmetric-morphing command rate", "%/s", (0.0, 5.0, 10.0, 25.0, 50.0, math.inf),
        lambda v: dict(morph_rate=v), 5000,
    ),
    "aileron": Task(
        "Remaining aileron effectiveness", "", (1.0, 0.75, 0.5, 0.3, 0.15, 0.0),
        lambda v: dict(morph_rate=math.inf, aileron_effect=(v, v)), 5010,
    ),
    "model_error": Task(
        "Model error, half-width", "", (0.0, 0.1, 0.2, 0.3, 0.4),
        lambda v: dict(morph_rate=math.inf, morph_aero=(1 - v, 1 + v),
                       inertia=(1 - v / 2, 1 + v / 2)), 5020,
    ),
    "delay": Task(
        "Transport delay of the lateral commands", "ms", (0.0, 20.0, 40.0, 60.0, 80.0),
        lambda v: dict(morph_rate=math.inf, delay=round(v / (1000 * DT))), 5030,
    ),
    "noise": Task(
        "Sensor noise, multiple of the nominal level", "x", (0.0, 0.5, 1.0, 2.0, 4.0),
        lambda v: dict(morph_rate=math.inf, noise=v), 5040,
    ),
}  # fmt: skip


class Level(NamedTuple):
    """Outcome at one level of one task."""

    level: float
    n: int
    lost: int  # runs in which the controller lost control
    lost_baseline: int
    rmse_deg: float  # mean roll-tracking RMS error over the runs both complete
    rmse_baseline_deg: float
    ratio: float
    ratio_upper: float  # one-sided upper confidence bound of the ratio
    met: bool


class Report(NamedTuple):
    controller: str
    margin: float
    max_loss: float
    n: int
    steps: int
    levels: dict[str, list[Level]]
    claims: dict[str, float]

    def tested_range(self, task: str) -> float | None:
        """The last level before the first one not met; None if the mildest is not met."""
        last = None
        for row in self.levels[task]:
            if not row.met:
                break
            last = row.level
        return last

    def claim_holds(self, task: str) -> bool:
        """Whether every level up to and including the claimed one is met."""
        rows = self.levels[task]
        end = [row.level for row in rows].index(self.claims[task])
        return all(row.met for row in rows[: end + 1])

    @property
    def accepted(self) -> bool | None:
        """All claims hold; None if none was made."""
        return all(self.claim_holds(t) for t in self.claims) if self.claims else None

    @property
    def standard(self) -> bool:
        """Whether the run used the benchmark's own scenario count and length."""
        return self.n == N_SCENARIOS and self.steps == STEPS


def scenarios(task: Task, level: float, n: int = N_SCENARIOS, steps: int = STEPS) -> Scenario:
    """The ``n`` scenarios of a level; flights and references are shared by all levels of a task."""
    kw = task.sampler(level)
    rate = kw.pop("morph_rate")
    keys = jax.random.split(jax.random.PRNGKey(task.seed), n)
    return jax.vmap(lambda k: sample_scenario(k, steps, rate, **kw))(keys)


def compare(
    level: float, cand: Metrics, base: Metrics, margin: float = MARGIN, max_loss: float = 0.0
) -> Level:
    """Apply the acceptance rule to paired per-scenario metrics."""
    n = cand.failed.size
    lost, lost_base = int(cand.failed.sum()), int(base.failed.sum())
    both = ~cand.failed & ~base.failed
    c, b = cand.roll_rmse_deg[both], base.roll_rmse_deg[both]
    mean_c = mean_b = ratio = upper = math.nan
    if both.sum() >= 2:
        idx = np.random.default_rng(0).integers(0, c.size, size=(RESAMPLES, c.size))
        mean_c, mean_b = float(c.mean()), float(b.mean())
        ratio = mean_c / mean_b
        upper = float(np.quantile(c[idx].mean(axis=1) / b[idx].mean(axis=1), CONFIDENCE))
    met = lost <= max_loss * n and upper <= 1 + margin  # False when the ratio is undefined (nan)
    return Level(level, n, lost, lost_base, mean_c, mean_b, ratio, upper, bool(met))


def build_setup() -> Setup:
    """Aircraft model, design grid, and the model-based designs with the fixed baseline weights."""
    return pipeline.build(BASELINE_WEIGHTS)


def scheduled(sched: Schedule) -> LateralFn:
    return lambda xw, phi_cmd, integ: lateral_law(sched, xw, phi_cmd, integ)


def run(
    setup: Setup,
    controller: LateralFn,
    *,
    name: str = "controller",
    tasks: Sequence[str] = tuple(TASKS),
    claims: Mapping[str, float] | None = None,
    margin: float = MARGIN,
    max_loss: float = 0.0,
    n: int = N_SCENARIOS,
    steps: int = STEPS,
) -> Report:
    """Fly ``controller`` and the baseline through ``tasks`` and apply the acceptance rule.

    ``controller`` is a :data:`morphjax.sim.LateralFn`: a JAX function
    ``(xw_meas, phi_cmd, integ_phi) -> [aileron deg, rudder deg, eta_a %]`` without
    internal state. ``setup`` must come from :func:`build_setup`, which fixes the baseline.
    """
    claims = dict(claims or {})
    if missing := set(claims) - set(tasks):
        raise ValueError(f"claims on tasks that are not run: {sorted(missing)}")
    for task, level in claims.items():
        if level not in TASKS[task].levels:
            raise ValueError(f"{task}={level} is not a tested level {TASKS[task].levels}")
    # The delay is a property of the path under test. The shared airspeed/altitude hold was
    # designed without delay, and delaying it too would add its own instability to the result.
    plant = setup.plant._replace(lateral_delay_only=True)
    lon = setup.schedules[BASELINE]
    fly = batch_rollout(plant, lon, controller)
    fly_base = batch_rollout(plant, lon, scheduled(lon))
    levels: dict[str, list[Level]] = {}
    for key in tasks:
        rows = []
        for level in TASKS[key].levels:
            scen = scenarios(TASKS[key], level, n, steps)
            cand, base = (scenario_metrics(f(scen), scen) for f in (fly, fly_base))
            rows.append(compare(level, cand, base, margin, max_loss))
        levels[key] = rows
    return Report(name, margin, max_loss, n, steps, levels, claims)


def load_controller(spec: str, setup: Setup) -> LateralFn:
    """Resolve ``--controller``: a model-based design, a policy file, or ``module:factory``.

    A factory is called with the :class:`~morphjax.pipeline.Setup` and returns a ``LateralFn``.
    """
    if spec in MODEL_BASED:
        return scheduled(setup.schedules[spec])
    if spec.endswith(".npz"):
        if Path(spec).name.startswith("residual"):
            raise ValueError("residual policies need their base law: pass a module:factory instead")
        return make_policy_lateral(setup.schedules[BASELINE], load_params(spec, PPOConfig()))
    module, sep, attr = spec.partition(":")
    if not sep:
        raise ValueError(
            f"unknown controller {spec!r}: use {MODEL_BASED}, a .npz, or module:factory"
        )
    return getattr(importlib.import_module(module), attr)(setup)


def parse_claim(text: str) -> tuple[str, float]:
    """``"delay=40"`` -> ``("delay", 40.0)``, checked against the tested levels."""
    task, sep, value = text.partition("=")
    if not sep or task not in TASKS:
        raise argparse.ArgumentTypeError(f"expected task=level with a task of {', '.join(TASKS)}")
    try:
        level = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if level not in TASKS[task].levels:
        raise argparse.ArgumentTypeError(
            f"{task} is tested at {', '.join(f'{v:g}' for v in TASKS[task].levels)}"
        )
    return task, level


def _level_text(task: Task, level: float) -> str:
    return "step" if math.isinf(level) else f"{level:g} {task.unit}".strip()


def to_markdown(rep: Report) -> str:
    """The report as Markdown: verdict, tested range per task, and every level."""
    verdict = {None: "no claim made", True: "PASS", False: "FAIL"}[rep.accepted]
    lines = [
        f"# Acceptance report: {rep.controller}",
        "",
        f"**Verdict: {verdict}**",
        "",
        f"Benchmark {BENCH_VERSION}, {rep.n} scenarios of {rep.steps * DT:g} s per level. "
        f"A level is met if the controller loses control in at most {100 * rep.max_loss:g} % of "
        f"the runs and its roll error is at most {1 + rep.margin:.2f} times that of the "
        f"gain-scheduled LQR (upper {100 * CONFIDENCE:g} % bound).",
        "",
    ]
    if not rep.standard:
        lines += [
            f"*Not a standard run: the benchmark uses {N_SCENARIOS} scenarios of "
            f"{STEPS * DT:g} s.*",
            "",
        ]
    lines += ["| Task | Tested range | Claim |", "|---|---|---|"]
    for key in rep.levels:
        task, end = TASKS[key], rep.tested_range(key)
        span = "none" if end is None else _level_text(task, task.levels[0])
        if end is not None and end != task.levels[0]:
            span += f" to {_level_text(task, end)}"
        claim = ""
        if key in rep.claims:
            ok = "holds" if rep.claim_holds(key) else "does not hold"
            claim = f"{_level_text(task, rep.claims[key])}: {ok}"
        lines.append(f"| {task.label} | {span} | {claim} |")
    for key, rows in rep.levels.items():
        lines += [
            "",
            f"## {TASKS[key].label}",
            "",
            "| Level | Lost (baseline) | Roll error (baseline) | Ratio (upper bound) | Met |",
            "|---:|---:|---:|---:|:---:|",
        ]
        for r in rows:
            lines.append(
                f"| {_level_text(TASKS[key], r.level)} | {r.lost} ({r.lost_baseline}) "
                f"| {r.rmse_deg:.2f}° ({r.rmse_baseline_deg:.2f}°) "
                f"| {r.ratio:.2f} ({r.ratio_upper:.2f}) | {'yes' if r.met else 'no'} |"
            )
    return "\n".join(lines) + "\n"


def to_dict(rep: Report) -> dict[str, Any]:
    """The report as strict JSON data; infinite levels and undefined ratios become None."""

    def num(x):
        return x if not isinstance(x, float) or math.isfinite(x) else None

    return {
        "benchmark": BENCH_VERSION,
        "morphjax": morphjax.__version__,
        "jax": jax.__version__,
        "controller": rep.controller,
        "margin": rep.margin,
        "max_loss": rep.max_loss,
        "n": rep.n,
        "steps": rep.steps,
        "standard": rep.standard,
        "accepted": rep.accepted,
        "claims": {
            t: {"level": num(v), "holds": rep.claim_holds(t)} for t, v in rep.claims.items()
        },
        "tasks": {
            key: {
                "label": TASKS[key].label,
                "unit": TASKS[key].unit,
                "levels_met": sum(1 for r in rows if r.met),
                "tested_range_index": next((i for i, r in enumerate(rows) if not r.met), len(rows))
                - 1,
                "levels": [{k: num(v) for k, v in r._asdict().items()} for r in rows],
            }
            for key, rows in rep.levels.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m morphjax.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--controller", required=True,
                    help=f"{', '.join(MODEL_BASED)}, a policy .npz, or module:factory")  # fmt: skip
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    ap.add_argument("--claim", type=parse_claim, action="append", default=[], metavar="TASK=LEVEL")
    ap.add_argument("--margin", type=float, default=MARGIN, help="allowed excess roll error")
    ap.add_argument("--max-loss", type=float, default=0.0, help="allowed share of lost runs")
    ap.add_argument("--n", type=int, default=N_SCENARIOS, help="scenarios per level")
    ap.add_argument("--steps", type=int, default=STEPS, help="control steps per scenario (50 Hz)")
    ap.add_argument("--out", type=Path, help="directory for report.md and report.json")
    args = ap.parse_args(argv)
    claims = dict(args.claim)
    if missing := set(claims) - set(args.tasks):
        ap.error(f"claims on tasks that are not run: {', '.join(sorted(missing))}")

    setup = build_setup()
    try:
        controller = load_controller(args.controller, setup)
    except (ValueError, ImportError, AttributeError, OSError) as e:
        ap.error(str(e))
    rep = run(setup, controller, name=args.controller, tasks=args.tasks, claims=claims,
              margin=args.margin, max_loss=args.max_loss, n=args.n, steps=args.steps)  # fmt: skip
    text = to_markdown(rep)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text, encoding="utf-8")
        (args.out / "report.json").write_text(
            json.dumps(to_dict(rep), indent=1, allow_nan=False) + "\n", encoding="utf-8"
        )
    return 1 if rep.accepted is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
