"""Tests for lyapunov-stability."""
import math
import pytest
from lyapunov_stability import LyapunovAnalyzer, StabilityClass


def test_positive_definite_paraboloid():
    """V = x^2 + y^2 is positive definite at origin."""
    a = LyapunovAnalyzer()
    V = lambda x, y: x**2 + y**2
    assert a.is_positive_definite(V, (0, 0), radius=1.0)


def test_not_positive_definite_saddle():
    """V = x^2 - y^2 is NOT positive definite (saddle point)."""
    a = LyapunovAnalyzer()
    V = lambda x, y: x**2 - y**2
    assert not a.is_positive_definite(V, (0, 0), radius=1.0)


def test_stable_system():
    """V = x^2 + y^2 → asymptotically stable at origin."""
    a = LyapunovAnalyzer()
    result = a.analyze(
        V=lambda x, y: x**2 + y**2,
        dVdx=lambda x, y: 2*x,
        dVdy=lambda x, y: 2*y,
        equilibrium=(0.0, 0.0),
    )
    assert result.is_positive_definite
    assert result.basin_radius > 0
    assert result.perturbation_delta_v > 0  # energy increases from perturbation


def test_basin_estimation():
    """Basin of attraction for V = x^2 + y^2 should be large."""
    a = LyapunovAnalyzer()
    V = lambda x, y: x**2 + y**2
    basin = a.estimate_basin(V, (0, 0), max_radius=5.0)
    assert basin > 4.0  # paraboloid is PD everywhere


def test_perturbation_response():
    """Small perturbation from origin in V=x^2+y^2 gives positive delta."""
    a = LyapunovAnalyzer()
    V = lambda x, y: x**2 + y**2
    dv = a.perturbation_response(V, (0, 0), delta=0.1)
    assert dv > 0  # V increases when moved away
    assert abs(dv - 0.02) < 0.001  # (0.1)^2 + (0.1)^2 = 0.02


def test_nonzero_equilibrium():
    """V = (x-1)^2 + (y-2)^2 centered at (1,2)."""
    a = LyapunovAnalyzer()
    V = lambda x, y: (x - 1)**2 + (y - 2)**2
    assert a.is_positive_definite(V, (1, 2), radius=1.0)
    result = a.analyze(V, equilibrium=(1, 2))
    assert result.is_positive_definite
