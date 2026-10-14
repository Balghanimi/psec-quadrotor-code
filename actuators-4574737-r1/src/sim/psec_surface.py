"""Phase-space energy-coupled (PSEC) sliding surface with a weighted energy norm.

Two properties define this implementation:

1. The energy norm carries a velocity weight ``a``::

       E_a = e^2 + a * edot^2

   The unweighted case a = 1 makes the input-decoupling coefficient
   ``1 + dsigma/dedot`` vanish inside the operating envelope, which destroys
   well-posedness of the equivalent control. See :func:`max_abs_dh_dedot`.

2. Both parameter conditions are stated and enforced here rather than being
   left implicit in the simulation code:

       alpha > beta / 8        monotonicity of e -> sigma(e, 0)
       beta * sqrt(a) < 4      well-posedness, i.e. 1 + dh/dedot > 0 globally
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ArrayLike = np.ndarray | float


@dataclass(frozen=True)
class PSECSurface:
    """Energy-coupled sliding surface ``sigma = edot + alpha*e + beta*e/(1+gamma*E_a)``.

    Parameters
    ----------
    alpha : float
        Base linear gain (rad/s). Lower bound of the effective gain.
    beta : float
        Energy-coupled correction gain (rad/s). ``alpha + beta`` is the
        near-origin effective gain.
    gamma : float
        Energy scaling parameter (1/rad^2). Sets the transition radius
        ``E_a = 1/gamma``.
    weight : float
        Velocity weight ``a`` in the energy norm. ``weight=1`` recovers the
        original (ill-posed) formulation.

    Raises
    ------
    ValueError
        If either parameter condition is violated.
    """

    alpha: float = 8.0
    beta: float = 16.0
    gamma: float = 20.0
    weight: float = 1.0 / 25.0

    def __post_init__(self) -> None:
        if self.alpha <= self.beta / 8.0:
            raise ValueError(
                f"monotonicity violated: alpha={self.alpha} must exceed "
                f"beta/8={self.beta / 8.0:.3f}"
            )
        if self.beta * np.sqrt(self.weight) >= 4.0:
            raise ValueError(
                f"well-posedness violated: beta*sqrt(a)="
                f"{self.beta * np.sqrt(self.weight):.3f} must be < 4"
            )

    # -- geometry ---------------------------------------------------------

    def energy(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        """Weighted phase-space energy norm ``e^2 + a*edot^2``."""
        return e**2 + self.weight * edot**2

    def compute(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        """Surface value ``sigma``."""
        return edot + self.alpha * e + self.beta * e / (1.0 + self.gamma * self.energy(e, edot))

    def effective_gain(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        """State-dependent gain ``c_eff = alpha + beta/(1+gamma*E_a)``.

        Note this is *not* ``dsigma/de``; it is easy to conflate the
        two. Use :meth:`dsigma_de` for the equivalent control.
        """
        return self.alpha + self.beta / (1.0 + self.gamma * self.energy(e, edot))

    # -- partial derivatives ---------------------------------------------

    def dsigma_de(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        """``dsigma/de = alpha + beta*(1 + gamma*E_a - 2*gamma*e^2)/(1+gamma*E_a)^2``."""
        d = 1.0 + self.gamma * self.energy(e, edot)
        return self.alpha + self.beta * (d - 2.0 * self.gamma * e**2) / d**2

    def dh_dedot(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        """``dh/dedot = -2*a*beta*gamma*e*edot/(1+gamma*E_a)^2``.

        This is the term that a constant-slope treatment omits. The
        coefficient of ``eddot`` in ``sigma_dot`` is ``1 + dh_dedot``.
        """
        d = 1.0 + self.gamma * self.energy(e, edot)
        return -2.0 * self.weight * self.beta * self.gamma * e * edot / d**2

    def input_coefficient(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        """``1 + dh/dedot`` -- the coefficient multiplying ``eddot`` in ``sigma_dot``.

        Bounded below by ``1 - beta*sqrt(a)/4 > 0`` under the constructor's
        well-posedness condition.
        """
        return 1.0 + self.dh_dedot(e, edot)

    # -- certified bounds -------------------------------------------------

    def max_abs_dh_dedot(self) -> float:
        """Supremum of ``|dh/dedot|`` over the whole phase plane, ``beta*sqrt(a)/4``.

        Derivation: ``|e*edot| <= E_a/(2*sqrt(a))`` by AM-GM, so
        ``|dh/dedot| <= sqrt(a)*beta*gamma*E_a/(1+gamma*E_a)^2``, whose maximum
        over ``E_a`` is attained at ``gamma*E_a = 1`` and equals
        ``beta*sqrt(a)/4``. Independent of gamma.
        """
        return self.beta * np.sqrt(self.weight) / 4.0

    def input_coefficient_bounds(self) -> tuple[float, float]:
        """Global bounds ``(1 - beta*sqrt(a)/4, 1 + beta*sqrt(a)/4)``."""
        m = self.max_abs_dh_dedot()
        return 1.0 - m, 1.0 + m

    def disturbance_inflation(self) -> float:
        """Factor by which the switching gain must exceed the disturbance bound.

        The closed loop under the corrected law satisfies
        ``sigma_dot = -K*sigma - eta*sgn(sigma) - (1 + dh/dedot)*d``, so the
        reaching condition requires ``eta > (1 + beta*sqrt(a)/4) * D``.
        """
        return 1.0 + self.max_abs_dh_dedot()


@dataclass(frozen=True)
class LinearSurface:
    """Constant-gain baseline ``sigma = edot + c*e``."""

    c: float = 10.0

    def compute(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return edot + self.c * e

    def dsigma_de(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.full_like(np.asarray(e, dtype=float), self.c)

    def input_coefficient(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.ones_like(np.asarray(e, dtype=float))

    def effective_gain(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.full_like(np.asarray(e, dtype=float), self.c)
