"""Consistency checks of the 6-DOF model: physics identities, derivatives, and transforms.

These do not compare against reference data; they check properties any
correct implementation must have, so a sign or frame error cannot hide behind
a plausible-looking trajectory.
"""

import json
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from morphjax.airframe import DEG, G
from morphjax.control import scheduling_point
from morphjax.dynamics import (
    Ix,
    Uncertainty,
    W,
    body_to_wind,
    dcm_body_to_ned,
    forces_moments,
    rk4_step,
    state_derivative,
    wind_to_body,
)
from morphjax.trim import trim


@pytest.fixture(scope="module")
def trimmed(plant):
    return trim(plant, 90.0, 3000.0, -12.5)


def _generic_state(tp, seed: int = 0):
    """A non-equilibrium state off every table breakpoint (rates, sideslip, asymmetric span)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(wind_to_body(tp.xw)).copy()
    x[Ix.V] = rng.uniform(0.5, 2.0)  # ft/s, a few degrees of sideslip at most
    x[Ix.P : Ix.R + 1] = rng.uniform(-0.08, 0.08, 3) + 0.013  # rad/s, nonzero
    x[Ix.PHI] = rng.uniform(-0.3, 0.3)
    x[Ix.THETA] += rng.uniform(-0.05, 0.05)
    x[Ix.PSI] = rng.uniform(-np.pi, np.pi)
    x[Ix.DA] = rng.uniform(-4.0, 4.0)
    x[Ix.DR] = rng.uniform(-4.0, 4.0)
    x[Ix.ETA_L], x[Ix.ETA_R] = rng.uniform(-24.0, -1.0, 2)
    cmd = np.asarray(tp.cmd) + rng.uniform(-1.0, 1.0, 6)
    return jnp.asarray(x), jnp.asarray(cmd)


def _skew(w):
    return jnp.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


# --------------------------------------------------------------------------- physics


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_power_balance(plant, trimmed, seed):
    # Rigid body: d/dt(1/2 m |v|^2 + m g h) = F . v and d/dt(1/2 w'Jw) = w . M,
    # where F and M are the non-gravitational force and moment. Coriolis and
    # gyroscopic terms do no work, and gravity enters only through h. This
    # catches sign or frame errors in the gravity vector, the position
    # kinematics, and the Euler equations.
    x, cmd = _generic_state(trimmed, seed)
    unc = Uncertainty(morph_aero=1.2, inertia=0.9, aileron_effect=0.7)
    d = state_derivative(plant, x, cmd, unc)
    force, moment, m, J = forces_moments(plant, x, unc)
    v, w = x[Ix.U : Ix.W + 1], x[Ix.P : Ix.R + 1]
    trans = m * v @ d[Ix.U : Ix.W + 1] + m * G * d[Ix.H]
    rot = w @ J @ d[Ix.P : Ix.R + 1]
    np.testing.assert_allclose(trans, force @ v, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rot, w @ moment, rtol=1e-10, atol=1e-12)


def test_euler_rates_match_the_rotation_matrix(trimmed):
    # Euler-angle kinematics must agree with R' = R [w]x for the body-to-NED DCM.
    for seed in range(3):
        x, _ = _generic_state(trimmed, seed)
        x = x.at[Ix.THETA].set(0.6)  # far from the small-angle regime
        euler = x[Ix.PHI : Ix.PSI + 1]
        w = x[Ix.P : Ix.R + 1]
        st, ct = jnp.sin(euler[1]), jnp.cos(euler[1])
        sf, cf = jnp.sin(euler[0]), jnp.cos(euler[0])
        euler_dot = jnp.array(
            [w[0] + st / ct * (w[1] * sf + w[2] * cf), w[1] * cf - w[2] * sf,
             (w[1] * sf + w[2] * cf) / ct]
        )  # fmt: skip
        r = dcm_body_to_ned(*euler)
        _, r_dot = jax.jvp(lambda e: dcm_body_to_ned(*e), (euler,), (euler_dot,))
        np.testing.assert_allclose(r_dot, r @ _skew(w), atol=1e-14)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)


def test_kinematic_rows_of_the_model(plant, trimmed):
    # The model's Euler-rate and position rows are exactly the kinematics above.
    x, cmd = _generic_state(trimmed)
    d = state_derivative(plant, x, cmd)
    r = dcm_body_to_ned(*x[Ix.PHI : Ix.PSI + 1])
    _, r_dot = jax.jvp(lambda e: dcm_body_to_ned(*e), (x[Ix.PHI : Ix.PSI + 1],), (d[6:9],))
    np.testing.assert_allclose(r_dot, r @ _skew(x[Ix.P : Ix.R + 1]), atol=1e-14)
    ned = r @ x[Ix.U : Ix.W + 1]
    np.testing.assert_allclose(d[Ix.NORTH : Ix.H + 1], [ned[0], ned[1], -ned[2]])


def test_wind_body_roundtrip(trimmed):
    for seed in range(3):
        x, _ = _generic_state(trimmed, seed)
        np.testing.assert_allclose(wind_to_body(body_to_wind(x)), x, rtol=1e-13, atol=1e-13)


def test_trim_is_an_equilibrium_of_the_integrator(plant, trimmed):
    # Integrating the nonlinear model from trim with the trim command must stay put
    # (apart from the position, which moves at constant velocity).
    x0 = wind_to_body(trimmed.xw)

    def step(x, _):
        return rk4_step(plant, x, trimmed.cmd, 0.02), None

    x1, _ = jax.lax.scan(step, x0, None, length=100)  # 2 s
    keep = np.array([i for i in range(18) if i not in (Ix.NORTH, Ix.EAST)])
    np.testing.assert_allclose(x1[keep], x0[keep], atol=1e-8)
    v_north = float(trimmed.xw[W.V]) * np.cos(float(trimmed.xw[W.BETA]))
    np.testing.assert_allclose(float(x1[Ix.NORTH]), 2.0 * v_north, rtol=1e-3)


def test_trim_physics(plant):
    # Thinner air at altitude needs more angle of attack at the same true airspeed,
    # and in level flight the pitch attitude equals the angle of attack (beta ~ 0).
    low, high = trim(plant, 90.0, 0.0, -12.5), trim(plant, 90.0, 9000.0, -12.5)
    assert float(high.xw[W.ALPHA]) > float(low.xw[W.ALPHA])
    for tp in (low, high):
        assert abs(float(tp.xw[W.BETA])) < 1 * DEG
        np.testing.assert_allclose(float(tp.xw[W.THETA]), float(tp.xw[W.ALPHA]), atol=1e-4)


# --------------------------------------------------------------------------- derivatives


def test_state_jacobian_matches_central_differences(plant, trimmed):
    # Off the table breakpoints the model is smooth, so forward-mode, reverse-mode
    # and central differences must all agree.
    x, cmd = _generic_state(trimmed)
    jac_x_fwd = jax.jacfwd(state_derivative, argnums=1)(plant, x, cmd)
    jac_x_rev = jax.jacrev(state_derivative, argnums=1)(plant, x, cmd)
    jac_u_fwd = jax.jacfwd(state_derivative, argnums=2)(plant, x, cmd)
    np.testing.assert_allclose(jac_x_fwd, jac_x_rev, rtol=1e-12, atol=1e-12)

    def central(f, z, eps):
        cols = [(f(z.at[j].add(eps)) - f(z.at[j].add(-eps))) / (2 * eps) for j in range(z.size)]
        return np.stack(cols, axis=1)

    fd_x = central(lambda s: state_derivative(plant, s, cmd), x, 1e-6)
    fd_u = central(lambda c: state_derivative(plant, x, c), cmd, 1e-6)
    np.testing.assert_allclose(jac_x_fwd, fd_x, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(jac_u_fwd, fd_u, rtol=1e-6, atol=1e-7)


def test_grad_of_a_scalar_through_rk4(plant, trimmed):
    # jax.grad of a scalar function of several RK4 steps against central differences.
    x0, cmd = _generic_state(trimmed, 1)

    @jax.jit
    def roll_after(x):
        def step(s, _):
            return rk4_step(plant, s, cmd, 0.02), None

        return jax.lax.scan(step, x, None, length=10)[0][Ix.PHI]

    g = jax.jit(jax.grad(roll_after))(x0)
    eps = 1e-6
    for j in (Ix.V, Ix.P, Ix.R, Ix.PHI, Ix.DA, Ix.ETA_L):
        fd = (roll_after(x0.at[j].add(eps)) - roll_after(x0.at[j].add(-eps))) / (2 * eps)
        np.testing.assert_allclose(g[j], fd, rtol=1e-6, atol=1e-9)


def test_trim_sensitivities_match_finite_differences(plant):
    # trim() is differentiated implicitly (custom_root); the result must be the
    # derivative of the converged solution.
    def solve(cond):
        tp = trim(plant, cond[0], cond[1], cond[2])
        return jnp.concatenate([tp.xw[jnp.array([W.ALPHA, W.THETA, W.DE, W.THR])]])

    cond = jnp.array([87.0, 3300.0, -9.0])
    jac = jax.jacrev(solve)(cond)  # reverse mode, as jax.grad uses
    for j, eps in enumerate((1e-3, 1e-1, 1e-3)):
        e = jnp.zeros(3).at[j].set(eps)
        fd = (solve(cond + e) - solve(cond - e)) / (2 * eps)
        np.testing.assert_allclose(jac[:, j], fd, rtol=1e-5, atol=1e-9)


def test_scheduling_point_slope_at_grid_edges(setup):
    # Fully extended / retracted wings sit exactly on the grid edges, where
    # jnp.clip would report a slope of 0.5 instead of 1.
    sched = setup.schedules["gs"]
    xw = jnp.asarray(setup.grid.xw[3, 1, 2])  # 90 kt, 5000 ft, eta_s = 0 (an edge)
    d = jax.jacfwd(lambda s: jnp.stack(scheduling_point(s, sched)))(xw)
    assert float(d[2, W.ETA_S]) == 1.0


# --------------------------------------------------------------------------- transforms


def test_jit_matches_eager(plant, trimmed):
    x, cmd = _generic_state(trimmed)
    np.testing.assert_allclose(
        jax.jit(state_derivative)(plant, x, cmd), state_derivative(plant, x, cmd), rtol=1e-13
    )
    np.testing.assert_allclose(
        jax.jit(rk4_step, static_argnames="dt")(plant, x, cmd, dt=0.02),
        rk4_step(plant, x, cmd, 0.02),
        rtol=1e-13,
    )


def test_vmap_matches_a_loop(plant, trimmed):
    pairs = [_generic_state(trimmed, s) for s in range(4)]
    xs, cmds = jnp.stack([p[0] for p in pairs]), jnp.stack([p[1] for p in pairs])
    unc = Uncertainty(jnp.array([1.0, 0.7, 1.3, 1.0]), jnp.ones(4), jnp.array([1, 1, 1, 0.3]))
    batched = jax.vmap(lambda x, c, u: rk4_step(plant, x, c, 0.02, u))(xs, cmds, unc)
    for i in range(4):
        u_i = Uncertainty(*(float(a[i]) for a in unc))
        np.testing.assert_allclose(
            batched[i], rk4_step(plant, xs[i], cmds[i], 0.02, u_i), rtol=1e-13, atol=1e-13
        )


def test_vmapped_trim_matches_single_trims(plant):
    v, h, e = jnp.array([70.0, 95.0]), jnp.array([500.0, 7000.0]), jnp.array([-25.0, -3.0])
    batched = jax.vmap(lambda a, b, c: trim(plant, a, b, c))(v, h, e)
    for i in range(2):
        single = trim(plant, v[i], h[i], e[i])
        np.testing.assert_allclose(batched.xw[i], single.xw, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(batched.cmd[i], single.cmd, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- precision

_FLOAT32_SCRIPT = textwrap.dedent(
    """
    import json, sys, warnings
    warnings.simplefilter("error")  # any silent float64 -> float32 truncation fails
    import jax, jax.numpy as jnp
    import morphjax
    jax.config.update("jax_enable_x64", False)
    from morphjax.aero import build_aero_model
    from morphjax.data import load_aero_tables
    from morphjax.dynamics import Plant, rk4_step, state_derivative
    plant = Plant(build_aero_model(load_aero_tables()))
    x, c = (jnp.asarray(v, dtype=jnp.float32) for v in json.loads(sys.stdin.read()))
    d = jax.jit(state_derivative)(plant, x, c)
    jac = jax.jit(jax.jacfwd(state_derivative, argnums=1))(plant, x, c)
    step = jax.jit(rk4_step, static_argnames="dt")(plant, x, c, dt=0.02)
    print(json.dumps({"dtype": [str(a.dtype) for a in (d, jac, step)],
                      "d": d.tolist(), "jac": jac.tolist(), "step": step.tolist()}))
    """
)


def test_float32_model_matches_float64(plant, trimmed):
    # morphjax runs in float64 by default; the model itself must still evaluate
    # cleanly in single precision (e.g. for accelerators), with no float64
    # constants leaking in, and agree with double precision to float32 accuracy.
    x, cmd = _generic_state(trimmed)
    x32, cmd32 = jnp.asarray(x, jnp.float32), jnp.asarray(cmd, jnp.float32)
    x, cmd = x32.astype(jnp.float64), cmd32.astype(jnp.float64)  # same inputs
    proc = subprocess.run(
        [sys.executable, "-c", _FLOAT32_SCRIPT],
        input=json.dumps([x.tolist(), cmd.tolist()]),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["dtype"] == ["float32"] * 3

    def close(got, want, rtol):
        want = np.asarray(want)
        scale = np.abs(want).max(axis=-1, keepdims=True) + 1.0
        assert np.max(np.abs(np.asarray(got) - want) / scale) < rtol

    close(out["d"], state_derivative(plant, x, cmd), 1e-5)
    close(out["jac"], jax.jacfwd(state_derivative, argnums=1)(plant, x, cmd), 1e-4)
    close(out["step"], rk4_step(plant, x, cmd, 0.02), 1e-6)


def test_default_precision_is_float64(plant, trimmed):
    # Importing morphjax enables x64; float32 inputs are promoted, not truncated.
    x, cmd = _generic_state(trimmed)
    assert jax.config.jax_enable_x64  # type: ignore[attr-defined]
    assert trimmed.xw.dtype == jnp.float64
    out = state_derivative(plant, x.astype(jnp.float32), cmd.astype(jnp.float32))
    assert out.dtype == jnp.float64
