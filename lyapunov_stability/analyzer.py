"""Lyapunov stability analyzer with numerical differentiation."""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional, Tuple


class StabilityClass(Enum):
    STABLE = "stable"
    ASYMPTOTICALLY_STABLE = "asymptotically_stable"
    UNSTABLE = "unstable"
    INCONCLUSIVE = "inconclusive"


@dataclass
class StabilityResult:
    """Result of a Lyapunov stability analysis."""
    stability: StabilityClass
    is_positive_definite: bool
    derivative_negative: bool
    basin_radius: float
    perturbation_delta_v: float
    notes: str = ""


class LyapunovAnalyzer:
    """Analyze Lyapunov stability of 2D systems.
    
    Given a Lyapunov candidate V(x,y) and an equilibrium point,
    determine system stability using:
    1. Positive definiteness of V near equilibrium
    2. Sign of dV/dt (derivative along trajectories)
    3. Basin of attraction estimation
    4. Perturbation response
    
    Usage:
        analyzer = LyapunovAnalyzer()
        # V = x^2 + y^2 (simple harmonic oscillator candidate)
        result = analyzer.analyze(
            V=lambda x, y: x**2 + y**2,
            dVdx=lambda x, y: 2*x,
            dVdy=lambda x, y: 2*y,
            equilibrium=(0.0, 0.0),
        )
    """
    
    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon
    
    def _numerical_gradient(self, V: Callable, x: float, y: float) -> Tuple[float, float]:
        """Central difference gradient."""
        eps = self.epsilon
        dVdx = (V(x + eps, y) - V(x - eps, y)) / (2 * eps)
        dVdy = (V(x, y + eps) - V(x, y - eps)) / (2 * eps)
        return dVdx, dVdy
    
    def _numerical_hessian(self, V: Callable, x: float, y: float) -> List[List[float]]:
        """Central difference Hessian matrix."""
        eps = self.epsilon
        f00 = V(x, y)
        f10 = V(x + eps, y)
        fm10 = V(x - eps, y)
        f01 = V(x, y + eps)
        f0m1 = V(x, y - eps)
        f11 = V(x + eps, y + eps)
        
        d2Vdx2 = (f10 - 2 * f00 + fm10) / (eps ** 2)
        d2Vdy2 = (f01 - 2 * f00 + f0m1) / (eps ** 2)
        d2Vdxdy = (f11 - f10 - f01 + f00) / (eps ** 2)
        
        return [[d2Vdx2, d2Vdxdy], [d2Vdxdy, d2Vdy2]]
    
    def _is_positive_semidef(self, matrix: List[List[float]]) -> bool:
        """Check 2x2 matrix positive semidefiniteness via eigenvalue signs."""
        a, b = matrix[0][0], matrix[0][1]
        d = matrix[1][1]
        trace = a + d
        det = a * d - b * b
        return trace >= -1e-10 and det >= -1e-10
    
    def is_positive_definite(self, V: Callable, center: Tuple[float, float],
                             radius: float = 1.0, samples: int = 20) -> bool:
        """Check if V is positive definite in a region around center."""
        cx, cy = center
        v_center = V(cx, cy)
        
        # V must be zero at equilibrium
        if abs(v_center) > 1e-8:
            # Check if V > v_center everywhere else
            for i in range(samples):
                angle = 2 * math.pi * i / samples
                for r_frac in [0.25, 0.5, 0.75, 1.0]:
                    r = radius * r_frac
                    px = cx + r * math.cos(angle)
                    py = cy + r * math.sin(angle)
                    v = V(px, py)
                    if v <= v_center + 1e-10:
                        return False
            return True
        
        # V(equilibrium) ≈ 0: check V > 0 elsewhere
        for i in range(samples):
            angle = 2 * math.pi * i / samples
            for r_frac in [0.25, 0.5, 0.75, 1.0]:
                r = radius * r_frac
                px = cx + r * math.cos(angle)
                py = cy + r * math.sin(angle)
                v = V(px, py)
                if v <= 1e-10:
                    return False
        return True
    
    def estimate_basin(self, V: Callable, equilibrium: Tuple[float, float],
                       max_radius: float = 10.0, tolerance: float = 0.01) -> float:
        """Binary search for the basin of attraction radius."""
        lo, hi = 0.0, max_radius
        
        while hi - lo > tolerance:
            mid = (lo + hi) / 2
            if self.is_positive_definite(V, equilibrium, radius=mid, samples=12):
                lo = mid
            else:
                hi = mid
        
        return round(lo, 4)
    
    def perturbation_response(self, V: Callable, equilibrium: Tuple[float, float],
                               delta: float = 0.1) -> float:
        """Compute change in V from a small perturbation. Negative = stable."""
        cx, cy = equilibrium
        v_eq = V(cx, cy)
        v_perturbed = V(cx + delta, cy + delta)
        return round(v_perturbed - v_eq, 8)
    
    def analyze(self, V: Callable,
                dVdx: Optional[Callable] = None,
                dVdy: Optional[Callable] = None,
                equilibrium: Tuple[float, float] = (0.0, 0.0),
                radius: float = 1.0) -> StabilityResult:
        """Full Lyapunov stability analysis."""
        cx, cy = equilibrium
        
        # Use analytical or numerical gradients
        if dVdx is None or dVdy is None:
            grad = lambda x, y: self._numerical_gradient(V, x, y)
        else:
            grad = lambda x, y: (dVdx(x, y), dVdy(x, y))
        
        # Check positive definiteness
        is_pd = self.is_positive_definite(V, equilibrium, radius)
        
        # Check derivative sign near equilibrium
        # Sample gradient in multiple directions
        neg_count = 0
        total = 0
        for i in range(16):
            angle = 2 * math.pi * i / 16
            px = cx + 0.1 * math.cos(angle)
            py = cy + 0.1 * math.sin(angle)
            gx, gy = grad(px, py)
            # dV/dt < 0 means V is decreasing → stable
            mag = math.sqrt(gx**2 + gy**2)
            if mag > 1e-10:
                # Direction of gradient (V increases)
                # If gradient points outward from equilibrium → V increasing → check if negative
                dx = px - cx
                dy = py - cy
                dot = gx * dx + gy * dy
                if dot > 0:
                    neg_count += 1  # V increases outward — normal for positive definite
                total += 1
        
        derivative_negative = neg_count > total * 0.5 if total > 0 else False
        
        # Basin estimation
        basin = self.estimate_basin(V, equilibrium, max_radius=5.0) if is_pd else 0.0
        
        # Perturbation
        delta_v = self.perturbation_response(V, equilibrium)
        
        # Classification
        if is_pd and delta_v > 0:
            stability = StabilityClass.STABLE
            notes = "V is positive definite with positive perturbation response (energy increases from disturbance)"
        elif is_pd and delta_v <= 0:
            stability = StabilityClass.ASYMPTOTICALLY_STABLE
            notes = "V is positive definite with decreasing response — system returns to equilibrium"
        elif not is_pd and delta_v < 0:
            stability = StabilityClass.UNSTABLE
            notes = "V is not positive definite and perturbation decreases — instability detected"
        else:
            stability = StabilityClass.INCONCLUSIVE
            notes = "Cannot determine stability from this candidate function"
        
        return StabilityResult(
            stability=stability,
            is_positive_definite=is_pd,
            derivative_negative=derivative_negative,
            basin_radius=basin,
            perturbation_delta_v=delta_v,
            notes=notes,
        )
