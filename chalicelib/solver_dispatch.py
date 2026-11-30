"""
Backward-compatible entry points. New code should use ``chalicelib.solvers.solve``.
"""
from chalicelib.solvers import PayloadError, solve


def solve_payload(payload):
    """Solve with whatever engine ``meta.solver`` names; returns a result dict."""
    return solve(payload)


def solve_scipy_slsqp(payload):
    """Legacy helper: force SciPy SLSQP regardless of ``meta.solver``."""
    payload = {**payload, "meta": {**payload.get("meta", {}), "solver": "scipy_slsqp"}}
    return solve(payload)


__all__ = ["solve_payload", "solve_scipy_slsqp", "PayloadError"]
