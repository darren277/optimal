"""trust-constr, L-BFGS-B and multi-start."""
import numpy as np
import pytest

from chalicelib.schema import PayloadError
from chalicelib.solvers import solve
from tests.test_solvers import hypertension_payload

DOUBLE_WELL = {"variables": [{"name": "a", "lower": -3, "upper": 3}], "objective": {"expr": "a**4 - 4*a**2 + a"},
               "initial_guess": [1.3]}  # inside the right-hand (local) well
GLOBAL_MIN = float(np.min((lambda g: g ** 4 - 4 * g ** 2 + g)(np.linspace(-3, 3, 600_001))))


@pytest.mark.parametrize("solver", ["scipy_slsqp", "scipy_trust_constr", "trust-constr"])
def test_constrained_methods_on_hypertension_payload(solver):
    r = solve(hypertension_payload(solver))
    assert r["status"] == "optimal" and r["fun"] == pytest.approx(-4105.0308, rel=1e-5)
    assert r["gradients"] == "autodiff"


def test_trust_constr_qcqp_and_indexed_model():
    p = {"meta": {"solver": "scipy_trust_constr"},
         "variables": [{"name": "a", "lower": None, "upper": None}, {"name": "b", "lower": None, "upper": None}],
         "parameters": {"Q": [[1, 0], [0, 1]]}, "objective": {"expr": "quad(Q, x)"},
         "constraints": [{"type": "eq", "expr": "a + b - 1"}, {"type": "ineq", "expr": "1 - a**2 - b**2"}]}
    r = solve(p)
    assert r["method"] == "trust-constr" and r["x"] == pytest.approx([0.5, 0.5], abs=1e-5)
    q = {"meta": {"solver": "scipy_trust_constr"}, "sets": {"assets": ["bonds", "stocks", "cash", "gold"]},
         "variables": [{"name": "w", "index": "assets", "lower": None, "upper": None}],
         "parameters": {"target": [0.4, 0.4, 0.1, 0.2]},
         "objective": {"expr": "sum((w[i] - target[i])**2 for i in assets)"},
         "constraints": [{"type": "eq", "expr": "sum(w) - 1"}]}
    assert list(solve(q)["variables"]["w"].values()) == pytest.approx([0.375, 0.375, 0.075, 0.175], abs=1e-5)


def test_lbfgsb_large_bound_constrained_problem_is_exact():
    n = 2000
    target = np.random.default_rng(0).uniform(-2, 2, n)
    p = {"meta": {"solver": "l-bfgs-b"}, "sets": {"i": n},
         "variables": [{"name": "w", "index": "i", "lower": -1, "upper": 1}], "parameters": {"t": target.tolist()},
         "objective": {"expr": "sum((w[k] - t[k])**2 for k in i)"}}
    r = solve(p)
    assert r["solver"] == "scipy_lbfgsb" and r["status"] == "optimal"
    assert r["fun"] == pytest.approx(float(np.sum((np.clip(target, -1, 1) - target) ** 2)), rel=1e-6)


def test_lbfgsb_rejects_constraints_and_scipy_rejects_integers():
    with pytest.raises(PayloadError, match="bounds only"):
        solve(hypertension_payload("scipy_lbfgsb"))
    with pytest.raises(PayloadError, match="pulp_cbc.*scip"):
        solve({"meta": {"solver": "scipy_trust_constr"}, "variables": [{"name": "a", "type": "integer"}],
               "objective": {"expr": "a"}})


@pytest.mark.parametrize("solver", ["scipy_slsqp", "scipy_trust_constr", "scipy_lbfgsb"])
def test_multi_start_escapes_the_local_minimum(solver):
    single = solve({"meta": {"solver": solver}, **DOUBLE_WELL})
    assert single["fun"] > GLOBAL_MIN + 1  # stuck in the right-hand well
    multi = solve({"meta": {"solver": solver}, **DOUBLE_WELL, "options": {"multi_start": 10, "seed": 3}})
    assert multi["fun"] == pytest.approx(GLOBAL_MIN, abs=1e-4)
    info = multi["multi_start"]
    assert info["starts"] == 10 and info["distinct_local_optima"] >= 2
    assert info["local_optima"][0] == pytest.approx(GLOBAL_MIN, abs=1e-4)


def test_multi_start_is_reproducible_and_respects_time_limit():
    p = {"meta": {"solver": "scipy_slsqp"}, **DOUBLE_WELL, "options": {"multi_start": 8, "seed": 42}}
    assert solve(p)["x"] == solve(p)["x"]
    r = solve({**p, "options": {"multi_start": 50, "seed": 1, "time_limit": 0}})
    assert r["multi_start"]["starts"] == 1 and "time limit" in r["multi_start"]["stopped"]


def test_multi_start_keeps_feasible_points_only():
    # minimise -a**2 on [-3, 3] subject to a >= 1: the -3 end is infeasible, so the answer must be a = 3
    p = {"meta": {"solver": "scipy_slsqp"}, "variables": [{"name": "a", "lower": -3, "upper": 3}],
         "objective": {"expr": "-(a**2)"}, "constraints": [{"type": "ineq", "expr": "a - 1"}],
         "options": {"multi_start": 15, "seed": 0}}
    r = solve(p)
    assert r["variables"]["a"] == pytest.approx(3, abs=1e-5) and r["constraints"][0]["satisfied"]


@pytest.mark.parametrize("options, solver, fragment", [
    ({"multi_start": 0}, "scipy_slsqp", "1 to 100"),
    ({"multi_start": 3}, "pulp_cbc", "already global"),
])
def test_multi_start_validation(options, solver, fragment):
    with pytest.raises(PayloadError, match=fragment):
        solve({"meta": {"solver": solver}, "variables": [{"name": "a", "lower": 0, "upper": 1}],
               "objective": {"expr": "a"}, "options": options})


def test_hints_cover_the_whole_scipy_family():
    from tests.test_indexed import TRANSPORT
    r = solve({"meta": {"solver": "scipy_trust_constr"}, **TRANSPORT})
    assert "pulp_cbc" in r["hint"]
    r = solve({"meta": {"solver": "scipy_lbfgsb"}, "variables": [{"name": "a", "lower": -2, "upper": 2}],
               "parameters": {"N": [[-1]]}, "objective": {"expr": "quad(N, x)"}})
    assert "multi_start" in r["hint"]
