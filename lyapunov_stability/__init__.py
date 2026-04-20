"""lyapunov-stability — Lyapunov stability analysis for agent systems.

Detects whether a multi-agent system is converging, diverging, or oscillating.
Real math: numerical differentiation, positive definiteness checking, basin estimation.
"""
__version__ = "0.1.0"
from .analyzer import LyapunovAnalyzer, StabilityResult, StabilityClass
__all__ = ["LyapunovAnalyzer", "StabilityResult", "StabilityClass"]
