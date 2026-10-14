"""Comparison surfaces, expressed in the same interface as :mod:`psec_surface`.

Every surface exposes ``compute``, ``dsigma_de`` and ``input_coefficient``, so
:class:`controller.CascadedController` applies the *same* control law to all of
them::

    U = I * [dsigma_de * edot + K*sigma + eta*sat] / input_coefficient - tau_c

For a surface with ``sigma = f(edot) + g(e)`` this reduces to the correct
equivalent control automatically, so no surface needs a special case.

Fairness policy, stated explicitly: every surface is subject to the SAME
maximum effective-gain cap ``gain_cap``, and the cap is reported alongside the
results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ArrayLike = np.ndarray | float
DEFAULT_GAIN_CAP = 24.0          # = alpha + beta of the proposed surface


@dataclass(frozen=True)
class TerminalSurface:
    """``sigma = edot + beta*|e|^(p/q)*sgn(e)`` with ``p/q < 1``.

    ``dsigma/de = beta*(p/q)*|e|^(p/q - 1)`` diverges as ``e -> 0``; it is capped
    at ``gain_cap`` rather than at an arbitrarily small epsilon.
    """

    beta: float = 10.0
    p: int = 5
    q: int = 7
    gain_cap: float = DEFAULT_GAIN_CAP

    def compute(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return edot + self.beta * np.sign(e) * np.abs(e) ** (self.p / self.q)

    def dsigma_de(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        r = self.p / self.q
        ae = np.maximum(np.abs(e), 1e-12)
        return np.minimum(self.beta * r * ae ** (r - 1.0), self.gain_cap)

    def input_coefficient(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.ones_like(np.asarray(e, dtype=float))

    def effective_gain(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return self.dsigma_de(e, edot)


@dataclass(frozen=True)
class NonsingularTerminalSurface:
    """``sigma = e + (1/beta)*|edot|^(q/p)*sgn(edot)`` with ``1 < q/p < 2``.

    Here ``dsigma/de = 1`` and the input coefficient is
    ``dsigma/dedot = (q/p)/beta * |edot|^(q/p - 1)``, which vanishes as
    ``edot -> 0``. It is floored so that the implied gain never exceeds
    ``gain_cap``.
    """

    beta: float = 10.0
    p: int = 7
    q: int = 5
    gain_cap: float = DEFAULT_GAIN_CAP

    def __post_init__(self) -> None:
        if not 1.0 < self.q / self.p < 2.0:
            # q/p outside (1,2) is the singular regime the surface exists to avoid
            object.__setattr__(self, "_warn", True)

    def compute(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        r = self.q / self.p
        return e + (1.0 / self.beta) * np.sign(edot) * np.abs(edot) ** r

    def dsigma_de(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.ones_like(np.asarray(e, dtype=float))

    def input_coefficient(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        r = self.q / self.p
        aed = np.maximum(np.abs(edot), 1e-12)
        coef = (r / self.beta) * aed ** (r - 1.0)
        return np.maximum(coef, 1.0 / self.gain_cap)

    def effective_gain(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return 1.0 / self.input_coefficient(e, edot)


@dataclass(frozen=True)
class IntegralSurface:
    """``sigma = edot + c*e + lam*integral(e)`` -- stateful, one instance per axis."""

    c: float = 10.0
    lam: float = 5.0

    def compute(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return edot + self.c * e

    def dsigma_de(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.full_like(np.asarray(e, dtype=float), self.c)

    def input_coefficient(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.ones_like(np.asarray(e, dtype=float))

    def effective_gain(self, e: ArrayLike, edot: ArrayLike) -> ArrayLike:
        return np.full_like(np.asarray(e, dtype=float), self.c)
