"""Cascaded quadrotor controller with the PSEC inner loop.

A surface whose slope depends on the error rate makes the naive control law
implicit in ``u`` and dependent on the disturbance. Both are avoided by a
single division by ``1 + dh/dedot``::

    U = I * [ dsigma/de * edot + K*sigma + eta*sat(sigma/phi) ] / (1 + dh/dedot) - tau_c

which yields exactly ``sigma_dot = -K*sigma - eta*sat - (1 + dh/dedot)*d``.
For a constant-gain surface ``1 + dh/dedot == 1`` and this reduces to the
conventional law, so the baselines are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NOMINAL = dict(mass=0.468, g=9.81, Ixx=4.856e-3, Iyy=4.856e-3, Izz=8.801e-3)


@dataclass
class CascadedController:
    """PD position outer loop plus sliding-mode attitude inner loop.

    Parameters
    ----------
    surface : object
        Must expose ``compute``, ``dsigma_de`` and ``input_coefficient``.
    kp_pos, kd_pos : float
        Outer-loop PD gains.
    k_att, eta_att : float
        Inner-loop proportional reaching gain and switching gain (rad/s^2).
        ``eta_att`` must exceed ``sup|1 + dh/dedot| * D`` on every axis for the
        benchmark disturbance bound ``D``; see
        :func:`benchmark.check_reaching_condition`.
    phi_sat : float
        Boundary-layer thickness of the ``sat`` function (rad/s).
    tau_max : float or None
        Per-axis torque limit (N.m). ``None`` disables saturation.
    """

    surface: object
    kp_pos: float = 6.0
    kd_pos: float = 4.0
    k_att: float = 5.0
    eta_att: float = 3.5            # > (1 + 0.8) * 1.8 = 3.24, the roll requirement
    phi_sat: float = 0.05
    tau_max: float | None = None
    mass: float = NOMINAL["mass"]
    g: float = NOMINAL["g"]
    inertia: tuple[float, float, float] = (
        NOMINAL["Ixx"], NOMINAL["Iyy"], NOMINAL["Izz"],
    )

    last_e_att: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_ed_att: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_coef: np.ndarray = field(default_factory=lambda: np.ones(3))
    saturated: bool = False

    def _sat(self, s: np.ndarray) -> np.ndarray:
        return np.clip(s / self.phi_sat, -1.0, 1.0)

    def compute(
        self,
        t: float,
        x: np.ndarray,
        p_ref: np.ndarray,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        psi_ref: float,
    ) -> np.ndarray:
        """Return the control vector ``[U1, tau_phi, tau_theta, tau_psi]``."""
        pos, eul, vel, om = x[:3], x[3:6], x[6:9], x[9:12]
        phi, theta, psi = eul

        # Outer PD loop: position error -> desired acceleration
        a_des = a_ref + self.kp_pos * (p_ref - pos) + self.kd_pos * (v_ref - vel)

        # Control allocation: acceleration -> thrust and desired attitude
        az_tot = max(a_des[2] + self.g, 0.5)
        u1 = self.mass * np.sqrt(a_des[0] ** 2 + a_des[1] ** 2 + az_tot**2)
        u1 = float(np.clip(u1, 0.1 * self.mass * self.g, 3.0 * self.mass * self.g))

        cp, sp = np.cos(psi_ref), np.sin(psi_ref)
        arg_phi = np.clip(self.mass * (a_des[0] * sp - a_des[1] * cp) / u1, -0.9, 0.9)
        phi_d = np.arcsin(arg_phi)
        cpd = max(np.cos(phi_d), 0.01)
        arg_th = np.clip(self.mass * (a_des[0] * cp + a_des[1] * sp) / (u1 * cpd), -0.9, 0.9)
        theta_d = np.arcsin(arg_th)

        att_des = np.array([phi_d, theta_d, psi_ref])
        att_act = np.array([phi, theta, psi])
        # Small-angle approximation: Euler rates ~ body rates
        e_att = att_des - att_act
        ed_att = -om

        coupling = np.array([
            (self.inertia[1] - self.inertia[2]) * om[1] * om[2],
            (self.inertia[2] - self.inertia[0]) * om[0] * om[2],
            (self.inertia[0] - self.inertia[1]) * om[0] * om[1],
        ])

        sigma = self.surface.compute(e_att, ed_att)
        fe = self.surface.dsigma_de(e_att, ed_att)
        coef = self.surface.input_coefficient(e_att, ed_att)

        bracket = fe * ed_att + self.k_att * sigma + self.eta_att * self._sat(sigma)
        torques = np.asarray(self.inertia) * bracket / coef - coupling

        self.last_e_att = e_att
        self.last_ed_att = ed_att
        self.last_coef = np.atleast_1d(coef).astype(float)

        self.saturated = False
        if self.tau_max is not None:
            clipped = np.clip(torques, -self.tau_max, self.tau_max)
            self.saturated = bool(np.any(np.abs(torques) > self.tau_max))
            torques = clipped

        return np.array([u1, torques[0], torques[1], torques[2]])


def rk4(plant, t: float, x: np.ndarray, u: np.ndarray, d: np.ndarray, dt: float) -> np.ndarray:
    """Classical fourth-order Runge-Kutta step with a zero-order-hold input."""
    k1 = plant.dynamics(t, x, u, d)
    k2 = plant.dynamics(t + dt / 2, x + dt / 2 * k1, u, d)
    k3 = plant.dynamics(t + dt / 2, x + dt / 2 * k2, u, d)
    k4 = plant.dynamics(t + dt, x + dt * k3, u, d)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
