"""SCIP solver: global optimality on MINLP / non-convex problems, checked against brute force."""
import itertools
import math

import numpy as np
import pytest

pytest.importorskip("pyscipopt")

from chalicelib.schema import PayloadError  # noqa: E402
from chalicelib.solvers import solve  # noqa: E402
from tests.test_indexed import TRANSPORT, staffing  # noqa: E402
from tests.test_solvers import hypertension_payload  # noqa: E402


def test_linear_problems_match_pulp():
    assert solve(hypertension_payload("scip"))["fun"] == pytest.approx(-4105.0308, rel=1e-6)
    p = staffing()
    p["meta"]["solver"] = "scip"
    r = solve(p)
    assert r["status"] == "optimal" and r["fun"] == pytest.approx(170) and r["variables"]["assign"]["cat"]["night"] == 0
    assert solve({"meta": {"solver": "scip"}, **TRANSPORT})["fun"] == pytest.approx(125)


def test_minlp_matches_brute_force():
    value, cost = [10, 8, 6], [1, 0.5, 0.2]
    p = {"meta": {"solver": "scip", "sense": "maximize"}, "sets": {"p": ["a", "b", "c"]},
         "variables": [{"name": "q", "index": "p", "type": "integer", "lower": 0, "upper": 20}],
         "parameters": {"value": value, "cost": cost},
         "objective": {"expr": "sum(value[i] * sqrt(q[i]) - cost[i] * q[i] for i in p)"},
         "constraints": [{"type": "ineq", "expr": "25 - sum(q)", "name": "capacity"}]}
    r = solve(p)
    best = max(sum(v * math.sqrt(q) - c * q for v, c, q in zip(value, cost, qs))
               for qs in itertools.product(range(21), repeat=3) if sum(qs) <= 25)
    assert r["status"] == "optimal" and r["is_mip"] and r["nonlinear_objective"]
    assert r["fun"] == pytest.approx(best, abs=1e-6)
    assert all(float(v).is_integer() for v in r["x"])


def test_nonconvex_global_optimum_beats_local_search():
    p = {"meta": {"solver": "scip"}, "variables": [{"name": "a", "lower": -3, "upper": 3}],
         "objective": {"expr": "a**4 - 4*a**2 + a"}}
    grid = np.linspace(-3, 3, 600_001)
    true_min = float(np.min(grid ** 4 - 4 * grid ** 2 + grid))
    r = solve(p)
    assert r["status"] == "optimal" and r["fun"] == pytest.approx(true_min, abs=1e-4)
    assert r["gap"] == pytest.approx(0, abs=1e-6) and r["dual_bound"] == pytest.approx(true_min, abs=1e-4)
    slsqp = solve({**p, "meta": {"solver": "scipy_slsqp"}, "initial_guess": [2.0]})
    assert slsqp["fun"] > true_min + 1  # the local optimum SLSQP gets stuck in


def test_trig_exp_abs_log_and_powers():
    p = {"meta": {"solver": "scip"},
         "variables": [{"name": "a", "lower": -2, "upper": 2}, {"name": "b", "lower": 0.1, "upper": 3}],
         "objective": {"expr": "sin(3*a) + exp(-b) + abs(a - b) + log10(b) + 2**a"}}
    A, B = np.meshgrid(np.linspace(-2, 2, 2001), np.linspace(0.1, 3, 2001))
    grid_min = float(np.min(np.sin(3 * A) + np.exp(-B) + np.abs(A - B) + np.log10(B) + 2 ** A))
    r = solve(p)
    assert r["status"] == "optimal" and r["fun"] <= grid_min + 1e-4


def test_nonlinear_constraints_and_binary_logic():
    # pick at most 2 sites (binary), each open site serves within a circle; maximise served value
    p = {"meta": {"solver": "scip", "sense": "maximize"}, "sets": {"s": 3},
         "variables": [{"name": "open", "index": "s", "type": "binary"},
                       {"name": "load", "index": "s", "lower": 0, "upper": 10}],
         "parameters": {"value": [3, 2, 4], "cap": [10, 10, 4]},
         "objective": {"expr": "sum(value[i] * load[i] for i in s)"},
         "constraints": [
             {"type": "ineq", "expr": "2 - sum(open)"},
             {"type": "ineq", "expr": "cap[i] * open[i] - load[i]", "forall": {"i": "s"}},
             {"type": "ineq", "expr": "120 - sum(load[i]**2 for i in s)"}]}
    r = solve(p)
    assert r["status"] == "optimal"
    assert sum(r["variables"]["open"].values()) <= 2
    assert sum(v ** 2 for v in r["variables"]["load"].values()) <= 120 + 1e-6
    assert all(c["satisfied"] for c in r["constraints"])


def test_infeasible_unbounded_and_constant_rows():
    base = {"meta": {"solver": "scip"}, "variables": [{"name": "a", "lower": 0, "upper": 1}], "objective": {"expr": "a"}}
    assert solve({**base, "constraints": [{"type": "ineq", "expr": "a**2 - 5"}]})["status"] == "infeasible"
    r = solve({**base, "constraints": [{"type": "ineq", "expr": "1 - 2", "name": "impossible"}]})
    assert r["status"] == "infeasible" and "impossible" in r["message"]
    assert solve({**base, "constraints": [{"type": "ineq", "expr": "2 - 1"}]})["status"] == "optimal"
    unb = {"meta": {"solver": "scip", "sense": "maximize"}, "variables": [{"name": "a", "lower": 0}],
           "objective": {"expr": "a"}}
    assert solve(unb)["status"] in ("unbounded", "infeasible")  # SCIP may report "infeasible or unbounded"


def test_unbounded_variables_really_are_free():
    # pyscipopt defaults lb to 0; null must mean -infinity
    r = solve({"meta": {"solver": "scip"}, "variables": [{"name": "a", "lower": None, "upper": None}],
               "objective": {"expr": "(a + 3)**2"}})
    assert r["variables"]["a"] == pytest.approx(-3, abs=1e-5)


def test_time_limit_returns_feasible_with_gap():
    # 40-item knapsack with a near-zero time limit: either solved instantly or stopped with an incumbent
    rng = np.random.default_rng(0)
    w, v = rng.integers(10, 60, 40).tolist(), rng.integers(10, 60, 40).tolist()
    p = {"meta": {"solver": "scip", "sense": "maximize"}, "sets": {"i": 40}, "options": {"time_limit": 0.01},
         "variables": [{"name": "take", "index": "i", "type": "binary"}],
         "parameters": {"w": w, "v": v}, "objective": {"expr": "dot(v, take)"},
         "constraints": [{"type": "ineq", "expr": "500 - dot(w, take)"}]}
    r = solve(p)
    assert r["status"] in ("optimal", "feasible", "not_solved")
    if r["status"] == "feasible":
        assert r["gap"] is not None and r["dual_bound"] >= r["fun"]


def test_comparisons_on_variables_rejected():
    with pytest.raises(PayloadError, match="comparisons"):
        solve({"meta": {"solver": "scip"}, "sets": {"i": 2}, "variables": [{"name": "w", "index": "i"}],
               "objective": {"expr": "sum(w[k] for k in i if w[k] > 0)"}})


def test_scip_accepts_integers_and_aliases():
    r = solve({"meta": {"solver": "pyscipopt"}, "variables": [{"name": "a", "type": "integer", "lower": 0, "upper": 10}],
               "objective": {"expr": "(a - 3.4)**2"}})
    assert r["solver"] == "scip" and r["variables"]["a"] == 3.0
