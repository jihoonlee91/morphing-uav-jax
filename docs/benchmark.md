# Acceptance benchmark, v0.1

`morphjax.bench` answers one question about a lateral flight controller, learned or not:
**over which conditions does it stay in control and track about as well as a model-based
baseline?** It flies the controller and the baseline through the same scenarios, raises the
severity step by step, and reports where the controller stops meeting the margin. If you
state a range in advance, it answers PASS or FAIL.

```bash
uv run python -m morphjax.bench --controller results/policies/ppo_dr_seed0.npz
uv run python -m morphjax.bench --controller lpv --margin 0.6 --claim delay=60 --out report
uv run python -m morphjax.bench --controller mypackage.control:make --claim aileron=0.3
```

`--out DIR` writes `report.md` and `report.json`. The exit code is 0 if every claim holds (or
none was made), 1 if one does not, and 2 for a usage error, so the command can gate a CI job.
A standard run takes a few minutes on a laptop CPU.

## Tasks

The aircraft is the span-morphing UAV of this repository. The controller tracks random
bank-angle commands for 15 s at 70–110 kt and 500–9,500 ft with the aileron, the rudder, and
asymmetric span. Each level has 128 scenarios. The levels of a task share flight conditions
and references, so only the stressor changes from one level to the next.

| Task | What gets worse | Levels, mildest first |
|---|---|---|
| `morphing` | Rate limit of the symmetric-span command | 0, 5, 10, 25, 50 %/s, step |
| `aileron` | Remaining aileron effectiveness | 1, 0.75, 0.5, 0.3, 0.15, 0 |
| `model_error` | Half-width *w* of random model errors: morphing aerodynamics × (1 ± *w*), inertia × (1 ± *w*/2) | 0, 0.1, 0.2, 0.3, 0.4 |
| `delay` | Transport delay of the lateral commands | 0, 20, 40, 60, 80 ms |
| `noise` | Sensor noise, as a multiple of `sim.NOISE_STD` | 0, 0.5, 1, 2, 4 |

In every task but `morphing`, the symmetric span also steps between far-apart targets every
2.5 s.

## Rule

A level is **met** if both hold:

1. The controller loses control in at most `--max-loss` of the runs. The default is 0.
2. Its roll-tracking error is at most `1 + --margin` times the baseline's. The default margin
   is 0.10. The error is the mean over scenarios of the RMS roll error, taken over the runs
   both controllers complete. The test uses the upper end of a one-sided 95 % bootstrap
   interval of the ratio, resampling scenarios in pairs, not the ratio itself.

The **tested range** of a task ends at the last level before the first one that is not met. A
level met beyond a failure does not count. A **claim** `task=level` holds if every level up to
and including that one is met, and the verdict is PASS if all claims hold. Claims must name a
tested level, because the harness does not interpolate.

Choose the margin and the claims before looking at results. A margin adjusted until the
verdict is PASS says nothing.

## Baseline

The baseline is the gain-scheduled LQR of this repository with its weights fixed in
`bench.BASELINE_WEIGHTS`. It was tuned on the learners' reward and stays stable with 60 ms of
delay at every design point. The controller under test and the baseline share the airspeed and
altitude hold.

The delay acts on the lateral commands only. The shared hold was designed without delay:
with 40 ms on its own commands, its frozen loop is unstable at 28 of the 63 design points.
Delaying it as well would charge that instability to the controller under test.
`scripts/evaluate.py`, and so the results table in the README, delays all six commands. Its
delay numbers are therefore not comparable with the ones here.

## Test your own controller

A controller is a JAX function without internal state,
`(xw_meas, phi_cmd, integ_phi) -> [aileron deg, rudder deg, eta_a %]`. It gets the measured
18-state vector (indices in `morphjax.dynamics.W`), the bank command (rad), and the integral of
the bank error (rad s). Positive aileron rolls toward positive bank. Expose a factory that takes
the `Setup` and returns the function:

```python
# mypackage/control.py
import jax.numpy as jnp
from morphjax.dynamics import W


def make(setup):
    def lateral(xw, phi_cmd, integ_phi):
        aileron = 40.0 * (phi_cmd - xw[W.PHI]) - 10.0 * xw[W.P]
        return jnp.array([aileron, 0.0, 0.0])

    return lateral
```

From Python:

```python
from morphjax import bench

setup = bench.build_setup()
report = bench.run(setup, make(setup), claims={"delay": 40.0}, margin=0.1)
print(report.accepted, report.tested_range("aileron"))
print(bench.to_markdown(report))
```

Policies trained with `scripts/train_policy.py` load directly from their `.npz` file, except the
residual ones, which need their base law and so a factory.

## Example

This is the standard run of one committed policy, `ppo_dr_seed0.npz`, at the default margin. It
shows what a report looks like. It is one training seed, not a ranking of methods.

| Task | Tested range |
|---|---|
| Symmetric-morphing command rate | 0 %/s to step |
| Remaining aileron effectiveness | 1 to 0.15 |
| Model error, half-width | 0 to 0.4 |
| Transport delay of the lateral commands | 0 ms to 60 ms |
| Sensor noise, multiple of the nominal level | 0 x to 4 x |

The range ends where a level is not met. For the delay task the report reads:

| Level | Lost (baseline) | Roll error (baseline) | Ratio (upper bound) | Met |
|---:|---:|---:|---:|:---:|
| 0 ms | 0 (0) | 0.48° (1.02°) | 0.47 (0.48) | yes |
| 20 ms | 0 (0) | 0.50° (1.03°) | 0.48 (0.49) | yes |
| 40 ms | 0 (0) | 0.51° (1.05°) | 0.49 (0.50) | yes |
| 60 ms | 0 (0) | 0.62° (1.07°) | 0.58 (0.61) | yes |
| 80 ms | 0 (0) | 2.13° (1.46°) | 1.45 (1.58) | no |

At 80 ms the policy still completes every run, but its roll error exceeds the margin, so the
tested range stops at 60 ms: `--claim delay=60` holds and `--claim delay=80` does not. In the
aileron task it stops at 0.15: with no aileron at all the policy loses control in 3 of 128 runs
and exceeds the margin.

## What a PASS does not say

- **Simulation only.** It holds for this model, these scenarios, and this baseline. It is not
  evidence of airworthiness.
- **Relative, not absolute.** Under severe stress the baseline degrades too. Meeting the margin
  there means "not much worse than the baseline", not "good". Read the error columns as well.
- **Finite samples.** No loss in 128 runs still allows a loss rate of up to about 2.3 % (95 %
  bound). Each level is tested on its own, with no correction for the number of levels.
- **One stressor at a time.** The tasks do not combine, say, delay with a failed aileron.
- **One policy at a time.** A learning *method* needs several training seeds; run the
  harness on each.

## Scope of v0.1 and what is planned

v0.1 covers lateral control under morphing, a degraded actuator, model error, delay, and noise.
Not in it yet: wind gusts and turbulence, a landing-approach task, controllers with internal
state, and stressors in combination. Task definitions, seeds, the rule, or the baseline
may change until v1.0; reports carry the benchmark version, and only reports with the same
version are comparable.
