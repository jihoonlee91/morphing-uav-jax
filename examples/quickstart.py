"""Quickstart: trim, linearize, design, fly, and differentiate, in under a minute on a CPU.

    uv run python examples/quickstart.py

Most of the run time is one-time JIT compilation. The first run also downloads
the NASA aerodynamic tables (1.1 MB, checked against a SHA-256 digest).
"""

import time

import jax
import numpy as np

import morphjax  # noqa: F401  (enables float64)
from morphjax import design
from morphjax.aero import build_aero_model
from morphjax.control import lateral_law, make_schedule
from morphjax.data import load_aero_tables
from morphjax.dynamics import Plant, W
from morphjax.scenarios import sample_scenario
from morphjax.sim import rollout
from morphjax.trim import linearize, trim

t0 = time.perf_counter()
plant = Plant(build_aero_model(load_aero_tables()))

# 1. Trim at 90 kt, 3,000 ft with both wingtips half retracted, then linearize.
#    The trim is a Newton solve on exact Jacobians; A and B come from jax.jacfwd.
tp = trim(plant, 90.0, 3000.0, -12.5)
A, B = linearize(plant, tp.xw, tp.cmd)
print(f"trim: alpha {np.rad2deg(float(tp.xw[W.ALPHA])):.2f} deg, residual {float(tp.residual):.1e}")
a_lat, _ = design.lateral_model(np.asarray(A), np.asarray(B))
print("open-loop lateral poles:", np.round(np.linalg.eigvals(a_lat[:4, :4]), 2))

# 2. Gain-scheduled LQR on the paper's 63-point grid (trimmed and linearized with vmap).
#    pipeline.build() does the same plus the LPV synthesis (an LMI solve).
grid = design.build_grid(plant)
sched = make_schedule(grid, design.longitudinal_gains(grid), design.lateral_gains_gs(grid))

# 3. Fly a random 15 s bank-angle scenario while the symmetric span steps
#    between short and long (morphing rate = inf), as one jitted lax.scan.
scen = sample_scenario(jax.random.PRNGKey(42), 750, float("inf"))
fly = jax.jit(lambda s: rollout(plant, sched, lambda x, p, i: lateral_law(sched, x, p, i), s))
traj = fly(scen)
err = np.rad2deg(np.asarray(traj.xw)[:, W.PHI] - np.asarray(scen.phi_cmd))
print(f"roll-tracking RMS error {np.sqrt(np.mean(err**2)):.2f} deg, ", end="")
print(f"lost control: {bool(traj.failed.any())}")

# 4. Everything is differentiable: sensitivity of the trim angle of attack to span
#    (implicit differentiation through the Newton solve).
dalpha = jax.grad(lambda e: trim(plant, 90.0, 3000.0, e).xw[W.ALPHA])(-12.5)
print(f"d(alpha_trim)/d(eta_s) = {np.rad2deg(float(dalpha)):.4f} deg per % span")
print(f"done in {time.perf_counter() - t0:.0f} s")
