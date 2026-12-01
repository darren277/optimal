"""Unit tests for the expression DSL, payload validation and both solver engines."""
import copy

import pytest

from chalicelib.expr import ExpressionError, names_used, parse
from chalicelib.schema import PayloadError, validate_payload
from chalicelib.solvers import solve

FOOD = {
    "sodium_mg": [2, 59, 79, 1, 1, 70, 490, 621],
    "potassium_mg": [429, 628, 558, 358, 705, 256, 115, 98],
    "fiber_g": [10.6, 0, 2.2, 2.6, 12.5, 0, 2.7, 0],
    "saturated_fat_g": [1.1, 1.0, 0, 0.1, 3.8, 1.0, 0.8, 18.9],
    "calories": [389, 208, 23, 89, 579, 165, 265, 402],
    "allergy": [0, 0, 0, 0, 1, 0, 0, 0],
}


def hypertension_payload(solver="scipy_slsqp"):
    """Exactly what gptstuff/tools/optimal.py sends."""
    return {
        "meta": {"problem_id": "htn-diet-v1", "solver": solver, "sense": "minimize"},
        "variables": [{"name": f"x{i}", "lower": 0, "upper": 10} for i in range(8)],
        "parameters": {k: [float(v) for v in vals] for k, vals in FOOD.items()},
        "objective": {"expr": "0.6*dot(sodium_mg,x) + 0.3*dot(saturated_fat_g,x)"
                              " - 0.4*dot(potassium_mg,x) - 0.2*dot(fiber_g,x)"},
        "constraints": [
            {"type": "ineq", "expr": "2000 - dot(calories,x)"},
            {"type": "ineq", "expr": "sum(x) - 5"},
            {"type": "eq", "expr": "dot(allergy,x)"},
        ],
        "initial_guess": [1.0] * 8,
    }


# --- expression DSL -------------------------------------------------------------

@pytest.mark.parametrize("expr", [
    "-x[0] + 2*x[1]", "x0 / 2", "x0**2", "A @ x", "sum(x[1:3])", "exp(-x0) + log(1 + x1)", "A[0, 1] * x0", "pi * x0",
])
def test_parse_accepts(expr):
    parse(expr)


@pytest.mark.parametrize("expr", [
    "__import__('os')", "x.__class__", "open('f')", "lambda: 1", "'a'", "x0 if x1 else x2",
    "dot(a=x)", "x0 in x", "sum(i for (i, j) in s)", "sum(i for i in range(3))", "{i: 1 for i in s}",
])
def test_parse_rejects(expr):
    with pytest.raises(ExpressionError):
        parse(expr)


def test_names_used_excludes_functions():
    assert names_used("dot(c, x) + sum(x) - budget") == {"c", "x", "budget"}


# --- validation -----------------------------------------------------------------

def test_validation_collects_all_errors():
    bad = {
        "meta": {"solver": "nope", "sense": "sideways"},
        "variables": [{"name": "x0", "lower": 5, "upper": 1}, {"name": "x0"}],
        "parameters": {"sum": [1]},
        "objective": {"expr": "dot(unknown, x)"},
        "constraints": [{"type": "lt", "expr": "x0"}],
    }
    with pytest.raises(PayloadError) as e:
        validate_payload(bad)
    msg = " | ".join(e.value.errors)
    for fragment in ("unknown solver", "meta.sense", "lower > upper", "duplicate variable", "reserved",
                     "unknown name(s): unknown", "constraints[0].type"):
        assert fragment in msg


def test_validation_rejects_integers_for_scipy():
    p = hypertension_payload()
    p["variables"][0]["type"] = "integer"
    with pytest.raises(PayloadError, match="pulp_cbc"):
        validate_payload(p)


def test_validation_defaults_and_aliases():
    p = validate_payload({"meta": {"solver": "PuLP", "sense": "max"}, "variables": [{"name": "y", "type": "binary"}],
                          "objective": "y"})
    assert p["meta"]["solver"] == "pulp_cbc" and p["meta"]["sense"] == "maximize"
    assert p["variables"][0]["lower"] == 0.0 and p["variables"][0]["upper"] == 1.0
    assert p["constraints"] == []


# --- SciPy ----------------------------------------------------------------------

def test_scipy_hypertension_payload_solves():
    r = solve(hypertension_payload("scipy_slsqp"))
    assert r["status"] == "optimal" and r["success"]
    assert r["fun"] == pytest.approx(-4105.0308, rel=1e-5)
    assert r["variables"]["x4"] == pytest.approx(0.0, abs=1e-6)  # almonds are excluded by the allergy constraint
    assert all(c["satisfied"] for c in r["constraints"])


def test_scipy_honors_maximize():
    p = {
        "meta": {"problem_id": "rev", "solver": "scipy_slsqp", "sense": "maximize"},
        "variables": [{"name": "p", "lower": 0, "upper": 200}],
        "parameters": {"A": 100, "B": 1},
        "objective": {"expr": "p * (A - B*p)"},
        "constraints": [],
    }
    r = solve(p)
    assert r["status"] == "optimal"
    assert r["variables"]["p"] == pytest.approx(50, abs=1e-3)
    assert r["fun"] == pytest.approx(2500, abs=1e-2)


def test_scipy_nonlinear_constraint_and_quad():
    # minimize x'Qx subject to x0 + x1 = 1  ->  x = (0.5, 0.5), f = 0.5
    p = {
        "meta": {"solver": "scipy_slsqp"},
        "variables": [{"name": "a", "lower": None, "upper": None}, {"name": "b", "lower": None, "upper": None}],
        "parameters": {"Q": [[1, 0], [0, 1]]},
        "objective": {"expr": "quad(Q, x)"},
        "constraints": [{"type": "eq", "expr": "a + b - 1"}, {"type": "ineq", "expr": "1 - a**2 - b**2"}],
    }
    r = solve(p)
    assert r["status"] == "optimal"
    assert r["x"] == pytest.approx([0.5, 0.5], abs=1e-5)


def test_scipy_infeasible_is_reported_not_raised():
    p = {
        "meta": {"solver": "scipy_slsqp"},
        "variables": [{"name": "a", "lower": 0, "upper": 1}],
        "objective": {"expr": "a"},
        "constraints": [{"type": "ineq", "expr": "a - 5"}],
    }
    r = solve(p)
    assert r["success"] is False
    assert r["status"] in ("infeasible", "failed")
    assert r["max_violation"] > 1


# --- PuLP -----------------------------------------------------------------------

def test_pulp_matches_scipy_on_hypertension_payload():
    r = solve(hypertension_payload("pulp_cbc"))
    assert r["status"] == "optimal"
    assert r["fun"] == pytest.approx(-4105.0308, rel=1e-6)


def test_pulp_classic_lp_with_matrix_constraints():
    # max 3a + 5b  s.t.  a <= 4, 2b <= 12, 3a + 2b <= 18  ->  a=2, b=6, obj=36
    p = {
        "meta": {"solver": "pulp_cbc", "sense": "maximize"},
        "variables": [{"name": "a", "lower": 0}, {"name": "b", "lower": 0}],
        "parameters": {"c": [3, 5], "A": [[1, 0], [0, 2], [3, 2]], "rhs": [4, 12, 18]},
        "objective": {"expr": "dot(c, x)"},
        "constraints": [{"type": "ineq", "expr": "rhs - A @ x", "name": "capacity"}],
    }
    r = solve(p)
    assert r["status"] == "optimal" and r["rows"] == 3
    assert r["variables"] == pytest.approx({"a": 2, "b": 6})
    assert r["fun"] == pytest.approx(36)
    assert r["constraints"][0]["name"] == "capacity"


def test_pulp_knapsack_binary():
    p = {
        "meta": {"problem_id": "knapsack", "solver": "pulp_cbc", "sense": "maximize"},
        "variables": [{"name": f"take{i}", "type": "binary"} for i in range(5)],
        "parameters": {"value": [10, 13, 7, 8, 4], "weight": [5, 6, 4, 3, 1], "cap": 10},
        "objective": {"expr": "dot(value, x)"},
        "constraints": [{"type": "ineq", "expr": "cap - dot(weight, x)"}],
    }
    r = solve(p)
    assert r["status"] == "optimal" and r["is_mip"]
    assert r["fun"] == pytest.approx(25)  # items 1, 3, 4: 13 + 8 + 4, weight 10
    assert all(v in (0.0, 1.0) for v in r["x"])


def test_pulp_integer_variables():
    # max a + b  s.t.  2a + 2b <= 7, integers  ->  obj 3 (LP relaxation would give 3.5)
    p = {
        "meta": {"solver": "pulp_cbc", "sense": "maximize"},
        "variables": [{"name": "a", "lower": 0, "type": "integer"}, {"name": "b", "lower": 0, "type": "integer"}],
        "objective": {"expr": "a + b"},
        "constraints": [{"type": "ineq", "expr": "7 - 2*a - 2*b"}],
    }
    assert solve(p)["fun"] == pytest.approx(3)


def test_pulp_infeasible_and_unbounded():
    base = {"meta": {"solver": "pulp_cbc"}, "variables": [{"name": "a", "lower": 0, "upper": 1}], "objective": {"expr": "a"}}
    infeasible = {**base, "constraints": [{"type": "ineq", "expr": "a - 5"}]}
    r = solve(infeasible)
    assert r["status"] == "infeasible" and r["x"] is None and not r["success"]

    unbounded = {"meta": {"solver": "pulp_cbc", "sense": "maximize"},
                 "variables": [{"name": "a", "lower": 0, "upper": None}], "objective": {"expr": "a"}}
    assert solve(unbounded)["status"] == "unbounded"


@pytest.mark.parametrize("objective", ["x0 * x1", "x0**2", "exp(x0)", "1 / x0", "dot(x, x)", "abs(x0)"])
def test_pulp_rejects_nonlinear(objective):
    p = {"meta": {"solver": "pulp_cbc"}, "variables": [{"name": "x0"}, {"name": "x1"}], "objective": {"expr": objective}}
    with pytest.raises(PayloadError, match="nonlinear|not linear|quadratic"):
        solve(p)


def test_pulp_allows_linear_division_and_unary_minus():
    p = {"meta": {"solver": "pulp_cbc", "sense": "maximize"}, "variables": [{"name": "a", "lower": 0, "upper": 4}],
         "objective": {"expr": "-(-a) / 2"}}
    assert solve(p)["fun"] == pytest.approx(2)


def test_shape_mismatch_is_payload_error():
    p = copy.deepcopy(hypertension_payload("pulp_cbc"))
    p["parameters"]["calories"] = [1.0, 2.0]
    with pytest.raises(PayloadError, match="could not evaluate|shape"):
        solve(p)
