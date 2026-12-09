"""Interpolation algorithms (all implemented from first principles)."""
import numpy as np

from .base import InterpolationError, Interpolant, find_interval, stencil_start
from .cubic_spline import NaturalCubicSpline, solve_tridiagonal
from .inverse import InverseResult, successive_approximation
from .lagrange import LagrangeInterpolant, barycentric_weights, lagrange_basis
from .linear import PiecewiseLinearInterpolant
from .newton import NewtonInterpolant, divided_difference_table
from .pchip import PchipInterpolant

METHODS = {
    "Lagrange": LagrangeInterpolant,
    "Newton divided difference": NewtonInterpolant,
    "Piecewise linear": PiecewiseLinearInterpolant,
    "Natural cubic spline": NaturalCubicSpline,
    "PCHIP (monotone cubic)": PchipInterpolant,
}
CORE_METHODS = list(METHODS)[:4]          # the four methods required by the specification
POLYNOMIAL_METHODS = ("Lagrange", "Newton divided difference")


def build(method, x, y, degree=None, dtype=np.float64):
    """Construct an interpolant by display name. `degree` only applies to Lagrange / Newton."""
    cls = METHODS[method]
    if method in POLYNOMIAL_METHODS:
        return cls(x, y, degree=degree, dtype=dtype)
    return cls(x, y, dtype=dtype)
