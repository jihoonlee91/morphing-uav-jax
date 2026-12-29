"""The acceptance harness: its rule on synthetic numbers, its bookkeeping, and short real runs."""

import argparse
import json
import math
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from morphjax import bench, pipeline
from morphjax.dynamics import Cmd, rk4_step
from morphjax.evaluation import Metrics
from morphjax.scenarios import sample_scenario
from morphjax.sim import DT, MAX_DELAY, delayed_command, initial_carry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bench_setup():
    return bench.build_setup()


def _metrics(rmse, failed=None) -> Metrics:
    rmse = np.asarray(rmse, dtype=float)
    failed = np.zeros(rmse.size, bool) if failed is None else np.asarray(failed)
    zero = np.zeros(rmse.size)
    return Metrics(failed, np.where(failed, np.nan, rmse), zero, zero, zero, zero, zero)


def _level(level, met):
    return bench.Level(level, 4, 0, 0, 1.0, 1.0, 1.0, 1.0, met)


def _report(met, claims=None):
    rows = [_level(v, m) for v, m in zip(bench.TASKS["delay"].levels, met, strict=True)]
    return bench.Report("x", 0.1, 0.0, 4, 50, {"delay": rows}, claims or {})


BASE = 1.0 + 0.3 * np.random.default_rng(1).random(64)


def test_rule_compares_paired_errors_with_the_margin():
    same = bench.compare(0.0, _metrics(BASE), _metrics(BASE))
    assert same.ratio == same.ratio_upper == 1.0 and same.met
    worse = _metrics(1.2 * BASE)
    assert not bench.compare(0.0, worse, _metrics(BASE), margin=0.1).met
    assert bench.compare(0.0, worse, _metrics(BASE), margin=0.25).met


def test_rule_uses_the_upper_bound_not_the_point_estimate():
    noisy = BASE * np.random.default_rng(2).choice([0.5, 1.6], size=BASE.size)
    r = bench.compare(0.0, _metrics(noisy), _metrics(BASE))
    assert r.ratio < r.ratio_upper
    margin = (r.ratio + r.ratio_upper) / 2 - 1  # between the estimate and its bound
    assert not bench.compare(0.0, _metrics(noisy), _metrics(BASE), margin=margin).met


def test_a_lost_run_fails_the_level_unless_allowed():
    failed = np.arange(BASE.size) == 3
    accurate = _metrics(0.5 * BASE, failed)
    r = bench.compare(0.0, accurate, _metrics(BASE))
    assert (r.lost, r.lost_baseline, r.met) == (1, 0, False)
    assert bench.compare(0.0, accurate, _metrics(BASE), max_loss=0.05).met


def test_undefined_ratio_is_never_met():
    all_lost = _metrics(BASE, np.ones(BASE.size, bool))
    r = bench.compare(0.0, _metrics(BASE), all_lost)
    assert math.isnan(r.ratio) and not r.met
    assert not bench.compare(0.0, all_lost, _metrics(BASE), max_loss=1.0).met


def test_tested_range_stops_at_the_first_level_not_met():
    assert _report([True, True, False, True, True]).tested_range("delay") == 20.0
    assert _report([False, True, True, True, True]).tested_range("delay") is None
    assert _report([True] * 5).tested_range("delay") == 80.0


def test_claims_need_every_level_up_to_the_claimed_one():
    met = [True, False, True, True, True]
    assert _report(met).accepted is None
    assert _report(met, {"delay": 0.0}).accepted is True
    assert _report(met, {"delay": 40.0}).accepted is False


def test_claim_parsing():
    assert bench.parse_claim("delay=40") == ("delay", 40.0)
    assert bench.parse_claim("morphing=inf") == ("morphing", math.inf)
    for bad in ("delay", "gust=1", "delay=30", "delay=x"):
        with pytest.raises(argparse.ArgumentTypeError):
            bench.parse_claim(bad)


def test_reports_are_strict_json_and_name_nonstandard_runs():
    rows = [_level(v, True) for v in bench.TASKS["morphing"].levels]
    rep = bench.Report("x", 0.1, 0.0, 4, 50, {"morphing": rows}, {"morphing": math.inf})
    data = json.loads(json.dumps(bench.to_dict(rep), allow_nan=False))
    assert data["accepted"] is True and data["standard"] is False
    assert data["tasks"]["morphing"]["tested_range_index"] == len(rows) - 1
    text = bench.to_markdown(rep)
    assert "**Verdict: PASS**" in text and "Not a standard run" in text


def test_levels_are_ordered_and_seeds_are_not_reused():
    for task in bench.TASKS.values():
        steps = np.diff([1e9 if math.isinf(v) else v for v in task.levels])
        assert (steps > 0).all() or (steps < 0).all()
    seeds = [t.seed for t in bench.TASKS.values()]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= 5000  # evaluate.py: 1000s and 2000s


def test_levels_of_a_task_share_flights():
    task = bench.TASKS["delay"]
    a, b = (bench.scenarios(task, v, n=3, steps=50) for v in (0.0, 60.0))
    np.testing.assert_array_equal(a.phi_cmd, b.phi_cmd)
    np.testing.assert_array_equal(a.v_kt, b.v_kt)
    assert (np.asarray(a.delay) == 0).all() and (np.asarray(b.delay) == 3).all()


def test_baseline_weights_are_the_tuned_design():
    assert pipeline.load_weights(ROOT / "results" / "lqr_weights.json") == bench.BASELINE_WEIGHTS


def test_delay_can_be_limited_to_the_lateral_commands(plant):
    buf = jnp.arange((MAX_DELAY + 1) * 6, dtype=float).reshape(MAX_DELAY + 1, 6)
    everything = delayed_command(plant, buf, jnp.asarray(2))
    np.testing.assert_array_equal(everything, buf[2])
    lateral = delayed_command(plant._replace(lateral_delay_only=True), buf, jnp.asarray(2))
    for i in range(6):
        row = 2 if i in (Cmd.DA, Cmd.DR, Cmd.ETA_A) else 0
        assert lateral[i] == buf[row, i]
    # The integrator sees that command: no hidden second path for the delay.
    scen = sample_scenario(jax.random.PRNGKey(0), 10, 0.0)
    x = initial_carry(plant, scen).x
    assert np.isfinite(np.asarray(rk4_step(plant, x, initial_carry(plant, scen).buf[0], DT))).all()


def test_baseline_meets_every_level_against_itself(bench_setup):
    ctrl = bench.load_controller("gs", bench_setup)
    rep = bench.run(bench_setup, ctrl, tasks=["delay"], claims={"delay": 80.0}, n=3, steps=100)
    assert rep.accepted is True
    assert all(r.ratio == 1.0 for r in rep.levels["delay"])


def make_inert(setup):
    """A factory for the module:factory test: hold the surfaces at zero."""
    assert "gs" in setup.schedules
    return lambda xw, phi_cmd, integ: jnp.zeros(3)


def test_uncontrolled_aircraft_is_rejected(bench_setup):
    ctrl = bench.load_controller(f"{__name__}:make_inert", bench_setup)
    rep = bench.run(bench_setup, ctrl, tasks=["noise"], claims={"noise": 0.0}, n=3, steps=250)
    assert rep.tested_range("noise") is None and rep.accepted is False


def test_unknown_controllers_are_refused(bench_setup):
    for spec in ("nope", "results/policies/residual_dr_seed0.npz"):
        with pytest.raises(ValueError):
            bench.load_controller(spec, bench_setup)


def test_command_line(tmp_path, monkeypatch, bench_setup):
    monkeypatch.setattr(bench, "build_setup", lambda: bench_setup)
    policy = str(ROOT / "results" / "policies" / "diffsim_dr_seed0.npz")
    quick = ["--tasks", "delay", "--n", "2", "--steps", "60", "--out", str(tmp_path)]
    code = bench.main(["--controller", policy, "--margin", "9", "--claim", "delay=20", *quick])
    data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == (0 if data["accepted"] else 1)
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith("# Acceptance report")
    with pytest.raises(SystemExit) as e:
        bench.main(["--controller", "nope", *quick])
    assert e.value.code == 2


def test_docs_controller_example_runs(bench_setup):
    text = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
    block = re.search(r"```python\n(# mypackage/control.py\n.*?)```", text, re.S)
    assert block, "docs/benchmark.md is missing the controller example"
    ns: dict = {}
    exec(compile(block.group(1), "docs/benchmark.md", "exec"), ns)
    ctrl = ns["make"](bench_setup)
    rep = bench.run(bench_setup, ctrl, tasks=["noise"], n=8, steps=500)
    mildest = rep.levels["noise"][0]
    assert mildest.lost == 0 and mildest.rmse_deg < 10.0  # crude, but it does fly
