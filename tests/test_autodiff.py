"""Autodiff gradients must match finite differences, and the SciPy path must use them."""
import numpy as np
import pytest

from chalicelib.expr import evaluate
from chalicelib.schema import PayloadError, validate_payload
from chalicelib.solvers import autodiff as ad
from chalicelib.solvers import solve
from chalicelib.solvers.backends import NumpyBackend
from chalicelib.solvers.common import build_env

PROBLEM = validate_payload({
    "meta": {"solver": "scipy_slsqp"},
    "sets": {"i": 4},
    "variables": [{"name": "w", "index": "i", "lower": 0.1, "upper": 3}, {"name": "z", "lower": 0.1, "upper": 3}],
    "parameters": {"Q": [[2, 0.5, 0, 0], [0.5, 1, 0, 0], [0, 0, 3, 1], [0, 0, 1, 2]], "c": [1, -2, 0.5, 3]},
    "objective": {"expr": "z"},
})


@pytest.mark.parametrize("expr", [
    "quad(Q, w) + dot(c, w)",
    "sum(exp(w[k]) * log(1 + w[k]) for k in i) / z",
    "sqrt(sum(square(w))) + sin(z) * cos(w[0]) - abs(w[1] - 2)",
    "z ** w[2] + 2 ** w[3] + w[0] ** 3 - log10(z)",
    "(Q @ w)[1] * z - 1 / w[0]",
])
def test_gradient_matches_finite_differences(expr):
    backend = NumpyBackend()
    x = np.array([0.7, 1.3, 2.1, 0.4, 1.7])
    out = evaluate(expr, build_env(PROBLEM, ad.leaves(x), as_array=lambda a: a), backend)
    grad = ad.gradient(out, 5)
    value = ad.value_of(out)

    def f(v):
        return float(np.asarray(evaluate(expr, build_env(PROBLEM, v), backend)))

    assert value == pytest.approx(f(x))
    h = 1e-6
    numeric = [(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(5)]
    assert grad == pytest.approx(numeric, rel=1e-5, abs=1e-6)


def test_comparison_on_decision_variable_is_rejected():
    with pytest.raises(PayloadError, match="^comparisons only work"):
        solve({"meta": {"solver": "scipy_slsqp"}, "sets": {"i": 2},
               "variables": [{"name": "w", "index": "i", "lower": 0, "upper": 1}],
               "objective": {"expr": "sum(w[k] for k in i if w[k] > 0.5)"}})


def test_scipy_reports_autodiff_and_linear_hint():
    r = solve({"meta": {"solver": "scipy_slsqp"}, "variables": [{"name": "a", "lower": 0, "upper": 4}],
               "objective": {"expr": "-a"}})
    assert r["gradients"] == "autodiff" and "pulp_cbc" in r["hint"]
    r = solve({"meta": {"solver": "scipy_slsqp"}, "variables": [{"name": "a", "lower": 0.1, "upper": 4}],
               "objective": {"expr": "(a - 2) ** 2"}})
    assert r["variables"]["a"] == pytest.approx(2, abs=1e-5) and "hint" not in r


def test_finite_difference_fallback_still_works():
    r = solve({"meta": {"solver": "scipy_slsqp"}, "options": {"autodiff": False},
               "variables": [{"name": "a", "lower": 0.1, "upper": 4}], "objective": {"expr": "(a - 2) ** 2"}})
    assert r["gradients"] == "finite_differences" and r["variables"]["a"] == pytest.approx(2, abs=1e-4)
