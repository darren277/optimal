"""problem_class is computed exactly from the schema: no LLM involved."""
import pytest

from chalicelib.schema import validate_payload
from chalicelib.solvers import solve
from chalicelib.solvers.classify import classify
from tests.test_indexed import TRANSPORT, staffing
from tests.test_solvers import hypertension_payload


def cls(payload):
    return classify(validate_payload(payload))


def two_vars(objective, constraints=(), types=("continuous", "continuous"), sense="minimize", solver="scipy_slsqp"):
    return {"meta": {"solver": solver if "integer" not in types and "binary" not in types else "scip", "sense": sense},
            "variables": [{"name": "a", "lower": -5, "upper": 5, "type": types[0]},
                          {"name": "b", "lower": -5, "upper": 5, "type": types[1]}],
            "parameters": {"Q": [[2, 1], [1, 3]], "N": [[1, 2], [2, 1]]},
            "objective": {"expr": objective},
            "constraints": [{"type": t, "expr": e} for t, e in constraints]}


@pytest.mark.parametrize("payload, kind, convex, recommended", [
    (hypertension_payload(), "LP", True, "pulp_cbc"),
    ({"meta": {"solver": "pulp"}, **TRANSPORT}, "LP", True, "pulp_cbc"),
    (staffing(), "MILP", None, "pulp_cbc"),
    (two_vars("quad(Q, x)", [("ineq", "a + b - 1")]), "QP", True, "scipy_slsqp"),
    (two_vars("quad(N, x)", [("ineq", "a + b - 1")]), "QP", False, "scip"),          # indefinite Hessian
    (two_vars("-(a**2) - b**2 + a", sense="maximize"), "QP", True, "scipy_slsqp"),  # concave max = convex
    (two_vars("a**2 + b**2", sense="maximize"), "QP", False, "scip"),
    (two_vars("a + b", [("ineq", "4 - a**2 - b**2")]), "QCQP", None, "scip"),
    (two_vars("exp(a) + log(b + 6)"), "NLP", None, "scip"),
    (two_vars("a**3 + b"), "NLP", None, "scip"),
    (two_vars("a / b"), "NLP", None, "scip"),
    (two_vars("abs(a) + b"), "NLP", None, "scip"),
    (two_vars("a * b", types=("integer", "continuous")), "MIQP", None, "scip"),
    (two_vars("sqrt(a + 6) - b", types=("integer", "integer")), "MINLP", None, "scip"),
])
def test_classification(payload, kind, convex, recommended):
    c = cls(payload)
    assert (c["type"], c["convex"], c["recommended_solver"]) == (kind, convex, recommended)


def test_details_and_feasibility_problem():
    c = cls(staffing())
    assert c["integer_variables"] == "all" and c["binary_only"] and c["variables"] == 9
    assert c["description"] == "Mixed-integer linear program with binary decisions"
    f = cls(two_vars("0", [("ineq", "a - b")]))
    assert f["objective_degree"] == 0 and "feasibility problem" in f["description"]
    n = cls(two_vars("exp(a)", [("eq", "a*b - 1")]))
    assert n["objective_degree"] == "nonlinear" and n["constraint_degree"] == 2


def test_powers_and_constant_exponents():
    assert cls(two_vars("(a + b)**2"))["type"] == "QP"
    assert cls(two_vars("a**0 + b"))["type"] == "LP"
    assert cls(two_vars("a**0.5"))["type"] == "NLP"
    assert cls(two_vars("2**a"))["type"] == "NLP"
    assert cls(two_vars("(a*b)**1"))["objective_degree"] == 2


def test_every_result_carries_problem_class_and_hints():
    r = solve(hypertension_payload("pulp_cbc"))
    assert r["problem_class"]["type"] == "LP" and "hint" not in r
    r = solve(hypertension_payload("scipy_slsqp"))
    assert "pulp_cbc" in r["hint"]
    p = staffing(); p["meta"]["solver"] = "scip"
    r = solve(p)
    assert r["problem_class"]["type"] == "MILP" and "pulp_cbc" in r["hint"]
    r = solve(two_vars("quad(N, x)", [("ineq", "a + b - 1")]))
    assert r["problem_class"]["convex"] is False and "scip" in r["hint"]
    r = solve(two_vars("quad(Q, x)", [("ineq", "a + b - 1")], solver="scip"))
    assert r["problem_class"]["convex"] is True and "scipy_slsqp" in r["hint"]


def test_classification_never_breaks_a_solve():
    # comparisons on indices are fine; a bad shape surfaces as 'unknown' instead of an exception
    p = {"meta": {"solver": "pulp_cbc"}, "sets": {"i": 3},
         "variables": [{"name": "y", "index": "i", "lower": 0, "upper": 1}],
         "objective": {"expr": "sum(y[k] for k in i if k != 1)"}}
    assert solve(p)["problem_class"]["type"] == "LP"
