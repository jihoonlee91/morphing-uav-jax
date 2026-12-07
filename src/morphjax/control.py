"""Runtime controllers: scheduled feedforward + feedback, all pure JAX.

Every controller sees the same measurement (wind-axis state) and the same
references. Gains and trim values are interpolated on the design grid at the
current flight condition ``rho = (V_syn, h, eta_s)``, clipped to the grid.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from morphjax.airframe import KT_TO_FPS, G
from morphjax.data import Table
from morphjax.design import DesignGrid
from morphjax.dynamics import Cmd, W
from morphjax.interp import clip, interp
from morphjax.trim import true_to_synthetic


class Schedule(NamedTuple):
    trim_x: Table  # rho -> trim wind-axis state (18)
    trim_u: Table  # rho -> trim command (6)
    k_lon: Table  # rho -> (2, 9) flattened
    k_lat: Table  # rho -> (3, 8) flattened


def make_schedule(grid: DesignGrid, k_lon: np.ndarray, k_lat: np.ndarray) -> Schedule:
    """Interpolation tables of the trim and of the gains ``(..., 2, 9)`` and ``(..., 3, 8)``."""
    grids = (jnp.asarray(grid.v_syn), jnp.asarray(grid.alt), jnp.asarray(grid.eta_s))
    shp = grid.residual.shape

    def tab(a):
        return Table(grids, jnp.asarray(np.asarray(a).reshape(*shp, -1)))

    return Schedule(tab(grid.xw), tab(grid.cmd), tab(k_lon), tab(k_lat))


def scheduling_point(xw: jnp.ndarray, sched: Schedule) -> tuple[jnp.ndarray, ...]:
    """``(V_syn, h, eta_s)`` of the current state, clipped to the design grid."""
    v_kt = xw[W.V] / KT_TO_FPS
    h = xw[W.H]
    rho = (true_to_synthetic(v_kt, clip(h, 0.0, 25000.0)), h, xw[W.ETA_S])
    # interp.clip, not jnp.clip: the span sits exactly on a grid edge whenever
    # the wing is fully extended or retracted, where jnp.clip's gradient is 0.5.
    return tuple(clip(r, g[0], g[-1]) for r, g in zip(rho, sched.trim_x.grids, strict=True))


def turn_rates(xw: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Steady coordinated-turn ``(q, r)`` at the current bank angle."""
    phi, theta, v = xw[W.PHI], xw[W.THETA], jnp.maximum(xw[W.V], 30.0)
    psi_dot = G * jnp.tan(phi) / v
    return psi_dot * jnp.sin(phi) * jnp.cos(theta), psi_dot * jnp.cos(phi) * jnp.cos(theta)


def longitudinal_law(
    sched: Schedule,
    xw: jnp.ndarray,
    v_cmd: jnp.ndarray,
    h_cmd: jnp.ndarray,
    integ_v: jnp.ndarray,
    integ_h: jnp.ndarray,
) -> jnp.ndarray:
    """Shared airspeed/altitude hold: returns ``(elevator, throttle)`` commands.

    ``v_cmd`` is in ft/s and ``h_cmd`` in ft; ``integ_v`` and ``integ_h`` are
    the integrals of the airspeed and altitude errors.
    """
    rho = scheduling_point(xw, sched)
    xt, ut = interp(sched.trim_x, *rho), interp(sched.trim_u, *rho)
    k = interp(sched.k_lon, *rho).reshape(2, 9)
    q_turn, _ = turn_rates(xw)
    dx = jnp.array(
        [
            xw[W.V] - v_cmd,
            xw[W.ALPHA] - xt[W.ALPHA],
            xw[W.Q] - q_turn,
            xw[W.THETA] - xt[W.THETA],
            xw[W.H] - h_cmd,
            xw[W.DE] - ut[Cmd.DE],
            xw[W.THR] - ut[Cmd.THR],
            integ_v,
            integ_h,
        ]
    )
    return jnp.array([ut[Cmd.DE], ut[Cmd.THR]]) + k @ dx


def lateral_error_state(
    sched: Schedule, xw: jnp.ndarray, phi_cmd: jnp.ndarray, integ_phi: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, tuple[jnp.ndarray, ...]]:
    """Deviation state of the lateral design model, the trim command, and ``rho``.

    The deviation is ``[beta, p, r - r_turn, phi - phi_cmd, da, dr, eta_a,
    integ_phi]`` relative to the scheduled trim, with ``r_turn`` the yaw rate
    of a coordinated turn at the current bank angle.
    """
    rho = scheduling_point(xw, sched)
    xt, ut = interp(sched.trim_x, *rho), interp(sched.trim_u, *rho)
    _, r_turn = turn_rates(xw)
    dx = jnp.array(
        [
            xw[W.BETA] - xt[W.BETA],
            xw[W.P],
            xw[W.R] - r_turn,
            xw[W.PHI] - phi_cmd,
            xw[W.DA] - ut[Cmd.DA],
            xw[W.DR] - ut[Cmd.DR],
            xw[W.ETA_A],
            integ_phi,
        ]
    )
    return dx, jnp.array([ut[Cmd.DA], ut[Cmd.DR], 0.0]), rho


def lateral_law(
    sched: Schedule, xw: jnp.ndarray, phi_cmd: jnp.ndarray, integ_phi: jnp.ndarray
) -> jnp.ndarray:
    """Scheduled state feedback: returns ``(aileron, rudder, eta_a)`` commands.

    This is the model-based :data:`morphjax.sim.LateralFn`; bind a schedule
    with ``lambda x, p, i: lateral_law(sched, x, p, i)``.
    """
    dx, u0, rho = lateral_error_state(sched, xw, phi_cmd, integ_phi)
    k = interp(sched.k_lat, *rho).reshape(3, 8)
    return u0 + k @ dx
