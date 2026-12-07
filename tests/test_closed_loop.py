"""Closed-loop stability of the shipped controllers on standard cases.

The design tests check each axis on its own design model. These close the loop
around the full nonlinear aircraft: the coupled longitudinal + lateral
linearization at trim, and time-domain responses to a bank step and to an
initial upset, at the centre and the corners of the evaluation envelope.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from morphjax.airframe import DEG, KT_TO_FPS
from morphjax.control import lateral_law, longitudinal_law
from morphjax.dynamics import Cmd, Ix, W, body_to_wind, state_derivative, wind_to_body
from morphjax.rl import PPOConfig, load_params, make_policy_lateral
from morphjax.scenarios import REF_WN, REF_ZETA, sample_scenario
from morphjax.sim import DT, initial_carry, rollout
from morphjax.trim import synthetic_to_true, trim

DESIGNS = ("fixed", "gs", "lpv")
# (synthetic airspeed kt, altitude ft, symmetric span %): nominal, the corners
# of the evaluation envelope (design points), and a point between design points.
CONDITIONS = [
    (90.0, 5000.0, -12.5),
    (70.0, 0.0, -25.0),
    (110.0, 10000.0, 0.0),
    (70.0, 10000.0, 0.0),
    (110.0, 0.0, -25.0),
    (85.0, 2500.0, -6.25),
]
OFF_GRID = (85.0, 2500.0, -6.25)
STEPS = 500  # 10 s
POLICY = Path(__file__).resolve().parents[1] / "results" / "policies" / "diffsim_dr_seed0.npz"

# Heading and horizontal position do not feed back into anything: they are
# neutrally stable for any controller and are left out of the eigenvalue check.
_NEUTRAL = (Ix.PSI, Ix.NORTH, Ix.EAST)
_KEEP = np.array([i for i in range(21) if i not in _NEUTRAL])


def _closed_loop_rate(plant, sched, z, v_cmd, h_cmd, eta_s):
    """Continuous-time closed loop: 18 plant states + 3 integrators, perfect sensing."""
    x, integ = z[:18], z[18:]
    xw = body_to_wind(x)
    lon = longitudinal_law(sched, xw, v_cmd, h_cmd, integ[0], integ[1])
    lat = lateral_law(sched, xw, 0.0, integ[2])
    cmd = jnp.zeros(6).at[Cmd.DE].set(lon[0]).at[Cmd.THR].set(lon[1])
    cmd = cmd.at[Cmd.DA].set(lat[0]).at[Cmd.DR].set(lat[1]).at[Cmd.ETA_A].set(lat[2])
    cmd = cmd.at[Cmd.ETA_S].set(eta_s)
    x_dot = state_derivative(plant, x, cmd, saturate=False)
    return jnp.concatenate([x_dot, jnp.array([xw[W.V] - v_cmd, xw[W.H] - h_cmd, xw[W.PHI]])])


@pytest.fixture(scope="module")
def coupled_jacobian(setup):
    @jax.jit
    def jac(sched, v_syn, h, eta_s):
        v = synthetic_to_true(v_syn, h)
        tp = trim(setup.plant, v, h, eta_s)
        z0 = jnp.concatenate([wind_to_body(tp.xw), jnp.zeros(3)])
        args = (v * KT_TO_FPS, h, eta_s)
        f = _closed_loop_rate(setup.plant, sched, z0, *args)
        a = jax.jacfwd(lambda z: _closed_loop_rate(setup.plant, sched, z, *args))(z0)
        return a, f

    return jac


@pytest.mark.parametrize("name", DESIGNS)
def test_coupled_linearization_is_stable(setup, coupled_jacobian, name):
    # Linearize the *whole* nonlinear loop (both axes, gain-scheduling terms,
    # turn-rate feedforward) instead of each axis' design model.
    for cond in CONDITIONS:
        a, f = coupled_jacobian(setup.schedules[name], *cond)
        if cond != OFF_GRID:
            # On a design point the scheduled trim is exact, so trim is an
            # equilibrium of the loop. Between points it is off by the
            # interpolation error, which the integrators absorb.
            assert np.abs(np.asarray(f)[_KEEP]).max() < 1e-8, cond
        eig = np.linalg.eigvals(np.asarray(a)[np.ix_(_KEEP, _KEEP)])
        assert eig.real.max() < -0.1, (name, cond, eig.real.max())


def _bank_command(phi_deg: float) -> np.ndarray:
    """A bank step at 1 s through the scenarios' second-order reference model (rad)."""
    x = v = 0.0
    out = np.zeros(STEPS)
    for k in range(STEPS):
        u = phi_deg * DEG if k * DT >= 1.0 else 0.0
        v += DT * (REF_WN**2 * (u - x) - 2 * REF_ZETA * REF_WN * v)
        x += DT * v
        out[k] = x
    return out


def _scenarios(phi_step_deg: float):
    """One quiet, frozen-shape scenario per standard condition with a bank step at 1 s."""
    out = []
    phi_cmd = jnp.asarray(_bank_command(phi_step_deg), dtype=float)
    for v_syn, h, eta_s in CONDITIONS:
        s = sample_scenario(jax.random.PRNGKey(0), STEPS, 0.0)
        out.append(
            s._replace(
                v_kt=jnp.asarray(synthetic_to_true(v_syn, h), dtype=float),
                h=jnp.asarray(h, dtype=float),
                phi_cmd=phi_cmd,
                eta_s_cmd=jnp.full(STEPS, eta_s, dtype=float),
            )
        )
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *out)


@pytest.fixture(scope="module")
def simulate(setup):
    """Batched rollout of a model-based design; the schedule is an argument (one compile)."""

    @jax.jit
    def run(sched, scen, upset):
        def one(s):
            carry = initial_carry(setup.plant, s)
            xw = body_to_wind(carry.x) + upset
            carry = carry._replace(x=wind_to_body(xw))
            lat = lambda x, p, i: lateral_law(sched, x, p, i)  # noqa: E731
            return rollout(setup.plant, sched, lat, s, carry)

        return jax.vmap(one)(scen)

    return run


def _check_step_response(traj, scen, settle_deg: float = 0.25):
    xw = np.asarray(traj.xw)
    assert not np.asarray(traj.failed).any()
    err = np.rad2deg(xw[..., W.PHI] - np.asarray(scen.phi_cmd))
    settled = np.abs(err[:, -100:]).max(axis=1)  # last 2 s
    overshoot = np.rad2deg(xw[..., W.PHI]).max(axis=1) - 20.0
    assert settled.max() < settle_deg, settled
    assert overshoot.max() < 4.0, overshoot  # of a 20 deg step
    assert np.rad2deg(np.abs(xw[..., W.BETA])).max() < 1.0  # coordinated
    assert np.abs(xw[..., W.H] - np.asarray(scen.h)[:, None]).max() < 5.0  # altitude held


@pytest.mark.parametrize("name", DESIGNS)
def test_bank_step_is_tracked(setup, simulate, name):
    scen = _scenarios(20.0)
    traj = simulate(setup.schedules[name], scen, jnp.zeros(18))
    _check_step_response(traj, scen)


@pytest.mark.parametrize("name", DESIGNS)
def test_recovers_from_an_upset(setup, simulate, name):
    # Start banked 15 deg, rolling at 10 deg/s, with 2 deg of sideslip; hold wings level.
    scen = _scenarios(0.0)
    upset = jnp.zeros(18).at[W.PHI].set(15 * DEG).at[W.P].set(10 * DEG).at[W.BETA].set(2 * DEG)
    traj = simulate(setup.schedules[name], scen, upset)
    xw = np.asarray(traj.xw)
    assert not np.asarray(traj.failed).any()
    phi = np.rad2deg(np.abs(xw[..., W.PHI]))
    assert phi[:, -100:].max() < 0.1  # back to wings level within 8 s
    assert (phi[:, 250:].max(axis=1) < 0.25 * phi[:, :250].max(axis=1)).all()  # decaying
    assert np.rad2deg(np.abs(xw[:, -100:, W.BETA])).max() < 0.5


def test_committed_policy_flies_the_standard_cases(setup):
    # The shipped diff-sim + domain-randomization policy on the same bank step.
    lon = setup.schedules["gs"]
    params = load_params(POLICY, PPOConfig())
    lateral = make_policy_lateral(lon, params)
    scen = _scenarios(20.0)
    traj = jax.jit(jax.vmap(lambda s: rollout(setup.plant, lon, lateral, s)))(scen)
    # No exact integral action in the network: a small steady-state error remains.
    _check_step_response(traj, scen, settle_deg=1.0)


def test_fast_morphing_does_not_destabilize(setup, simulate):
    # Symmetric span stepping between short and long every 2.5 s while banking.
    keys = jax.random.split(jax.random.PRNGKey(7), len(CONDITIONS))  # same shape: no recompile
    scen = jax.vmap(lambda k: sample_scenario(k, STEPS, math.inf))(keys)
    for name in DESIGNS:
        traj = simulate(setup.schedules[name], scen, jnp.zeros(18))
        assert not np.asarray(traj.failed).any()
        err = np.rad2deg(np.asarray(traj.xw)[..., W.PHI] - np.asarray(scen.phi_cmd))
        assert np.sqrt(np.mean(err**2, axis=1)).max() < 3.0
