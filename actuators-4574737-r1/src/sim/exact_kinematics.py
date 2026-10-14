"""Exact-kinematics variant of the cascaded controller (Step-2 experimental copy).

The approximate inner loop in :mod:`controller` sets ``e = eta_d - eta`` but takes
``edot = -omega`` and omits the desired-attitude derivatives. Here the error rate is
the true one,

    eta_dot = W(eta) omega,        e_dot = eta_d_dot - W(eta) omega,
    e_ddot  = eta_d_ddot - W_dot omega - W J^-1 (tau - omega x J omega) - W d,

and the torque is chosen so that every axis obeys the analysed reaching law with the
disturbance transformed by ``W``:

    tau = omega x J omega + J W^-1 [ eta_d_ddot - W_dot omega + Lambda^-1 B ],
    B   = dsigma/de * e_dot + K sigma + eta sat(sigma / phi),
    => sigma_dot = -K sigma - eta sat(sigma / phi) - Lambda W d          (J nominal).

``eta_d`` is produced by the outer loop of :class:`controller.CascadedController`
(reproduced here operation for operation); its first two time derivatives are the
analytic derivatives of that same function of the state along the closed loop. They
require a constant position set-point and yaw reference, which is what the benchmark
uses; anything else is refused rather than differentiated as if it were constant.
The law is defined for |theta| < pi/2 (det W = 1 / cos theta).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from controller import CascadedController

E3 = np.array([0.0, 0.0, 1.0])


# -- ZYX Euler kinematics ------------------------------------------------------

def euler_rate_matrix(eul: np.ndarray) -> np.ndarray:
    """``W(eta)`` with ``eta_dot = W omega`` (body rates), exactly as in the plant."""
    ph, th = eul[0], eul[1]
    sph, cph, tth, cth = np.sin(ph), np.cos(ph), np.tan(th), np.cos(th)
    return np.array([[1.0, sph * tth, cph * tth],
                     [0.0, cph, -sph],
                     [0.0, sph / cth, cph / cth]])


def euler_rate_matrix_inv(eul: np.ndarray) -> np.ndarray:
    """Closed-form ``W(eta)^-1``; ``det W = 1 / cos(theta)``."""
    ph, th = eul[0], eul[1]
    sph, cph, sth, cth = np.sin(ph), np.cos(ph), np.sin(th), np.cos(th)
    return np.array([[1.0, 0.0, -sth],
                     [0.0, cph, sph * cth],
                     [0.0, -sph, cph * cth]])


def euler_rate_matrix_dot(eul: np.ndarray, eul_dot: np.ndarray) -> np.ndarray:
    """``dW/dt = dW/dphi * phi_dot + dW/dtheta * theta_dot`` (W does not depend on psi)."""
    ph, th = eul[0], eul[1]
    sph, cph, sth, cth, tth = np.sin(ph), np.cos(ph), np.sin(th), np.cos(th), np.tan(th)
    d_ph = np.array([[0.0, cph * tth, -sph * tth],
                     [0.0, -sph, -cph],
                     [0.0, cph / cth, -sph / cth]])
    d_th = np.array([[0.0, sph / cth**2, cph / cth**2],
                     [0.0, 0.0, 0.0],
                     [0.0, sph * sth / cth**2, cph * sth / cth**2]])
    return d_ph * eul_dot[0] + d_th * eul_dot[1]


def thrust_direction(eul: np.ndarray) -> np.ndarray:
    """``R(eta) e3``, the direction of the thrust in the plant's translational dynamics."""
    ph, th, ps = eul
    return np.array([np.cos(ph) * np.sin(th) * np.cos(ps) + np.sin(ph) * np.sin(ps),
                     np.cos(ph) * np.sin(th) * np.sin(ps) - np.sin(ph) * np.cos(ps),
                     np.cos(ph) * np.cos(th)])


def thrust_direction_dot(eul: np.ndarray, eul_dot: np.ndarray) -> np.ndarray:
    """``d(R e3)/dt`` by the chain rule in the Euler angles."""
    ph, th, ps = eul
    sph, cph, sth, cth, sps, cps = np.sin(ph), np.cos(ph), np.sin(th), np.cos(th), np.sin(ps), np.cos(ps)
    jac = np.array([[-sph * sth * cps + cph * sps, cph * cth * cps, -cph * sth * sps + sph * cps],
                    [-sph * sth * sps - cph * cps, cph * cth * sps, cph * sth * cps + sph * sps],
                    [-sph * cth, -cph * sth, 0.0]])
    return jac @ eul_dot


# -- outer loop with analytic derivatives ---------------------------------------

@dataclass
class AttitudeReference:
    """Outer-loop output and its first two time derivatives along the closed loop."""

    att: np.ndarray
    att_dot: np.ndarray
    att_ddot: np.ndarray
    u1: float
    clips: dict = field(default_factory=dict)


def _quotient(a, ad, add, b, bd, bdd):
    """``f = a/b`` with first and second derivatives."""
    f = a / b
    fd = (ad * b - a * bd) / b**2
    fdd = add / b - 2.0 * ad * bd / b**2 - a * bdd / b**2 + 2.0 * a * bd**2 / b**3
    return f, fd, fdd


def _asin(s, sd, sdd):
    """``arcsin`` with derivatives; ``c = cos(arcsin s)`` must be positive."""
    x = np.arcsin(s)
    c = np.cos(x)
    xd = sd / c
    xdd = (sdd + s * xd**2) / c
    return x, xd, xdd, c


def attitude_reference(x, p_ref, v_ref, a_ref, psi_ref, kp, kd, mass, g) -> AttitudeReference:
    """The outer loop of :class:`controller.CascadedController` and its derivatives.

    The value is computed with the same operations and saturations as the original
    controller. A saturated quantity is constant while it saturates, so its derivatives
    are zero there; which saturations are active is returned in ``clips``.
    """
    if np.any(np.asarray(v_ref) != 0.0) or np.any(np.asarray(a_ref) != 0.0):
        raise ValueError("derivatives implemented for a constant set-point (v_ref = a_ref = 0)")
    pos, eul, vel, om = x[:3], x[3:6], x[6:9], x[9:12]

    # value: identical operations to CascadedController.compute
    a_des = a_ref + kp * (p_ref - pos) + kd * (v_ref - vel)
    az_tot = max(a_des[2] + g, 0.5)
    u1_raw = mass * np.sqrt(a_des[0] ** 2 + a_des[1] ** 2 + az_tot**2)
    u1 = float(np.clip(u1_raw, 0.1 * mass * g, 3.0 * mass * g))
    cp, sp = np.cos(psi_ref), np.sin(psi_ref)
    s1_raw = mass * (a_des[0] * sp - a_des[1] * cp) / u1
    arg_phi = np.clip(s1_raw, -0.9, 0.9)
    phi_d = np.arcsin(arg_phi)
    cpd = max(np.cos(phi_d), 0.01)
    s2_raw = mass * (a_des[0] * cp + a_des[1] * sp) / (u1 * cpd)
    arg_th = np.clip(s2_raw, -0.9, 0.9)
    theta_d = np.arcsin(arg_th)
    clips = dict(az=a_des[2] + g < 0.5, u1=u1 != u1_raw, phi=arg_phi != s1_raw,
                 cpd=np.cos(phi_d) < 0.01, theta=arg_th != s2_raw)

    # derivatives: a_des_dot = -kp v - kd a, a = (u1/m) R e3 - g e3 (translational plant)
    n3 = thrust_direction(eul)
    eul_dot = euler_rate_matrix(eul) @ om
    n3_dot = thrust_direction_dot(eul, eul_dot)
    a_true = (u1 / mass) * n3 - g * E3
    ad = -kp * vel - kd * a_true
    z, zd = az_tot, (0.0 if clips["az"] else ad[2])
    nrm = u1_raw / mass
    nd = (a_des[0] * ad[0] + a_des[1] * ad[1] + z * zd) / nrm
    ud = 0.0 if clips["u1"] else mass * nd
    a_true_dot = (ud / mass) * n3 + (u1 / mass) * n3_dot
    add = -kp * a_true - kd * a_true_dot
    zdd = 0.0 if clips["az"] else add[2]
    ndd = (ad[0] ** 2 + ad[1] ** 2 + zd**2 + a_des[0] * add[0] + a_des[1] * add[1] + z * zdd - nd**2) / nrm
    udd = 0.0 if clips["u1"] else mass * ndd

    P = mass * (a_des[0] * sp - a_des[1] * cp)
    Pd, Pdd = mass * (ad[0] * sp - ad[1] * cp), mass * (add[0] * sp - add[1] * cp)
    s1, s1d, s1dd = _quotient(P, Pd, Pdd, u1, ud, udd)
    if clips["phi"]:
        s1, s1d, s1dd = arg_phi, 0.0, 0.0
    ph_d, ph_dd, ph_ddd, c1 = _asin(s1, s1d, s1dd)
    if clips["cpd"]:
        raise ValueError("cos(phi_d) floor active; derivative not defined")
    c1d = -np.sin(ph_d) * ph_dd
    c1dd = -np.cos(ph_d) * ph_dd**2 - np.sin(ph_d) * ph_ddd
    V, Vd, Vdd = u1 * c1, ud * c1 + u1 * c1d, udd * c1 + 2.0 * ud * c1d + u1 * c1dd
    Q = mass * (a_des[0] * cp + a_des[1] * sp)
    Qd, Qdd = mass * (ad[0] * cp + ad[1] * sp), mass * (add[0] * cp + add[1] * sp)
    s2, s2d, s2dd = _quotient(Q, Qd, Qdd, V, Vd, Vdd)
    if clips["theta"]:
        s2, s2d, s2dd = arg_th, 0.0, 0.0
    th_d, th_dd, th_ddd, _ = _asin(s2, s2d, s2dd)

    return AttitudeReference(att=np.array([phi_d, theta_d, psi_ref]),
                             att_dot=np.array([ph_dd, th_dd, 0.0]),       # psi_ref is constant
                             att_ddot=np.array([ph_ddd, th_ddd, 0.0]),
                             u1=u1, clips=clips)


# -- the controller ---------------------------------------------------------------

@dataclass
class ExactKinematicsController(CascadedController):
    """Same gains, outer loop and surface interface; exact inner-loop kinematics."""

    last_ref: AttitudeReference | None = None
    last_sigma: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def compute(self, t, x, p_ref, v_ref, a_ref, psi_ref) -> np.ndarray:
        """Return the control vector ``[U1, tau_phi, tau_theta, tau_psi]``."""
        ref = attitude_reference(x, p_ref, v_ref, a_ref, psi_ref,
                                 self.kp_pos, self.kd_pos, self.mass, self.g)
        eul, om = x[3:6], x[9:12]
        if abs(np.cos(eul[1])) < 1e-6:
            raise ValueError("|theta| = pi/2: Euler kinematics singular")
        W = euler_rate_matrix(eul)
        eul_dot = W @ om
        e_att = ref.att - eul
        ed_att = ref.att_dot - eul_dot                      # true error rate

        sigma = self.surface.compute(e_att, ed_att)
        fe = self.surface.dsigma_de(e_att, ed_att)
        coef = self.surface.input_coefficient(e_att, ed_att)
        bracket = fe * ed_att + self.k_att * sigma + self.eta_att * self._sat(sigma)
        v = ref.att_ddot - euler_rate_matrix_dot(eul, eul_dot) @ om + bracket / coef
        J = np.asarray(self.inertia)
        torques = np.cross(om, J * om) + J * (euler_rate_matrix_inv(eul) @ v)

        self.last_e_att = e_att
        self.last_ed_att = ed_att
        self.last_coef = np.atleast_1d(coef).astype(float)
        self.last_sigma = np.atleast_1d(sigma).astype(float)
        self.last_ref = ref

        self.saturated = False
        if self.tau_max is not None:
            clipped = np.clip(torques, -self.tau_max, self.tau_max)
            self.saturated = bool(np.any(np.abs(torques) > self.tau_max))
            torques = clipped

        return np.array([ref.u1, torques[0], torques[1], torques[2]])
