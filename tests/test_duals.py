"""LP sensitivity: every shadow price and reduced cost is checked against an actual re-solve."""
import copy

import numpy as np
import pytest

from chalicelib.solvers import solve

SOLVERS = ["pulp_cbc", pytest.param("scip", marks=pytest.mark.skipif(
    __import__("importlib").util.find_spec("pyscipopt") is None, reason="pyscipopt not installed"))]
DELTA = 1e-2  # PuLP reads CBC solutions with ~8 significant digits; 1e-4 differences are noise


def random_lp(seed, sense):
    rng = np.random.default_rng(seed)
    n, m = 6, 4
    A = rng.uniform(0.5, 3.0, (m, n)).round(2)
    b = rng.uniform(5, 15, m).round(2)
    c = rng.uniform(1, 9, n).round(2)
    if sense == "minimize":   # cover A x >= b cheaply, with a total-quantity equality
        cons = [{"type": "ineq", "expr": f"dot(A[{i}], x) - b[{i}]"} for i in range(m)]
        cons.append({"type": "eq", "expr": f"sum(x) - {float(rng.uniform(12, 20)):.2f}"})
    else:                     # spend capacities b - A x >= 0 for maximum value
        cons = [{"type": "ineq", "expr": f"b[{i}] - dot(A[{i}], x)"} for i in range(m)]
        cons.append({"type": "eq", "expr": f"x[0] + x[1] - {float(rng.uniform(0.5, 1.5)):.2f}"})
    return {"meta": {"sense": sense}, "variables": [{"name": f"x{j}", "lower": 0} for j in range(n)],
            "parameters": {"A": A.tolist(), "b": b.tolist(), "c": c.tolist()},
            "objective": {"expr": "dot(c, x)"}, "constraints": cons}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("seed", range(4))
def test_shadow_prices_and_reduced_costs_match_resolves(solver, sense, seed):
    p = random_lp(seed, sense)
    p["meta"]["solver"] = solver
    base = solve(p)
    assert base["status"] == "optimal"
    for i, entry in enumerate(base["constraints"]):
        relaxed = copy.deepcopy(p)
        relaxed["constraints"][i]["expr"] = f"({p['constraints'][i]['expr']}) + {DELTA}"
        r = solve(relaxed)
        assert r["status"] == "optimal"
        assert (r["fun"] - base["fun"]) / DELTA == pytest.approx(entry["shadow_price"], abs=1e-3, rel=1e-3), \
            f"constraint {i} ({entry['type']})"
    for j in range(6):
        name = f"x{j}"
        if base["variables"][name] > 1e-7:
            assert base["reduced_costs"][name] == pytest.approx(0, abs=1e-6)  # basic variables
            continue
        pushed = copy.deepcopy(p)
        pushed["variables"][j]["lower"] = DELTA
        r = solve(pushed)
        if r["status"] != "optimal":
            continue
        assert (r["fun"] - base["fun"]) / DELTA == pytest.approx(base["reduced_costs"][name], abs=1e-3, rel=1e-3), name


@pytest.mark.parametrize("solver", SOLVERS)
def test_forall_rows_get_a_shadow_price_each(solver):
    from tests.test_indexed import TRANSPORT
    p = {"meta": {"solver": solver}, **copy.deepcopy(TRANSPORT)}
    base = solve(p)
    demand = base["constraints"][1]
    assert isinstance(demand["shadow_price"], list) and len(demand["shadow_price"]) == 3
    # relaxing market m's demand row by one unit = needing one unit less there
    for k, market in enumerate(["x", "y", "z"]):
        q = copy.deepcopy(p)
        q["parameters"]["demand"][market] -= DELTA
        r = solve(q)
        assert (r["fun"] - base["fun"]) / DELTA == pytest.approx(demand["shadow_price"][k], abs=1e-3)
    assert set(base["reduced_costs"]["ship"]) == {"a", "b"}


@pytest.mark.parametrize("solver", SOLVERS)
def test_no_sensitivity_for_integer_or_nonlinear_models(solver):
    from tests.test_indexed import staffing
    p = staffing()
    p["meta"]["solver"] = solver
    assert "reduced_costs" not in solve(p) and "shadow_price" not in solve(p)["constraints"][0]
    if solver == "scip":
        r = solve({"meta": {"solver": "scip"}, "variables": [{"name": "a", "lower": 0, "upper": 3}],
                   "objective": {"expr": "(a - 1)**2"}, "constraints": [{"type": "ineq", "expr": "a - 2"}]})
        assert "reduced_costs" not in r
