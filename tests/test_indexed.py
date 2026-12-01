"""Indexed modelling: sets, variable blocks, label-keyed parameters, generator sums, forall constraints."""
import pytest

from chalicelib.schema import PayloadError, validate_payload
from chalicelib.solvers import solve


def staffing(solver="pulp_cbc"):
    """3 nurses x 3 shifts: cover demand at minimum cost; Cat can't do nights; at most 2 shifts each."""
    return {
        "meta": {"problem_id": "nurse-roster", "solver": solver, "sense": "minimize"},
        "sets": {"nurses": ["ann", "bob", "cat"], "shifts": ["am", "pm", "night"]},
        "variables": [{"name": "assign", "index": ["nurses", "shifts"], "type": "binary"}],
        "parameters": {
            "cost": {"ann": 50, "bob": 42, "cat": 38},                                  # inferred: nurses
            "night_premium": 10,
            "demand": {"index": ["shifts"], "values": [2, 1, 1]},
            "avail": {"index": ["nurses", "shifts"], "values": {"cat": {"night": 0}}, "default": 1},
        },
        "objective": {"expr": "sum(cost[n] * assign[n, s] for n in nurses for s in shifts)"
                              " + night_premium * sum(assign[n, 2] for n in nurses)"},
        "constraints": [
            {"type": "ineq", "expr": "sum(assign[n, s] for n in nurses) - demand[s]", "forall": {"s": "shifts"},
             "name": "coverage"},
            {"type": "ineq", "expr": "2 - sum(assign[n, :])", "forall": ["n in nurses"], "name": "max_shifts"},
            {"type": "eq", "expr": "assign[n, s]", "forall": {"n": "nurses", "s": "shifts"},
             "where": "avail[n, s] < 1", "name": "unavailable"},
        ],
    }


def test_staffing_milp_with_labels():
    r = solve(staffing())
    assert r["status"] == "optimal"
    a = r["variables"]["assign"]
    assert set(a) == {"ann", "bob", "cat"} and set(a["ann"]) == {"am", "pm", "night"}
    assert a["cat"]["night"] == 0
    # coverage met per shift
    for s, need in {"am": 2, "pm": 1, "night": 1}.items():
        assert sum(a[n][s] for n in a) >= need
    # cheapest: cat am+pm (76), bob am+night (42+42+10=94), total 170
    assert r["fun"] == pytest.approx(170)
    cov = next(c for c in r["constraints"] if c.get("name") == "coverage")
    assert cov["rows"] == 3 and cov["labels"] == ["am", "pm", "night"] and cov["satisfied"]
    unavailable = next(c for c in r["constraints"] if c.get("name") == "unavailable")
    assert unavailable["labels"] == ["cat,night"]
    assert len(r["x"]) == 9


TRANSPORT = {
    "sets": {"plants": ["a", "b"], "markets": ["x", "y", "z"]},
    "variables": [{"name": "ship", "index": ["plants", "markets"], "lower": 0, "upper": None}],
    "parameters": {
        "supply": {"a": 20, "b": 30},
        "demand": {"x": 10, "y": 25, "z": 15},
        "cost": {"a": {"x": 2, "y": 4, "z": 5}, "b": {"x": 3, "y": 1, "z": 7}},  # inferred: plants x markets
    },
    "objective": {"expr": "sum(cost[p, m] * ship[p, m] for p in plants for m in markets)"},
    "constraints": [
        {"type": "ineq", "expr": "supply[p] - sum(ship[p, :])", "forall": {"p": "plants"}},
        {"type": "eq", "expr": "sum(ship[p, m] for p in plants) - demand[m]", "forall": {"m": "markets"}},
    ],
}


@pytest.mark.parametrize("solver", ["pulp_cbc", "scipy_slsqp"])
def test_transportation_lp_both_solvers(solver):
    r = solve({"meta": {"solver": solver}, **TRANSPORT})
    assert r["status"] == "optimal"
    assert r["fun"] == pytest.approx(125, abs=1e-4)
    assert r["variables"]["ship"]["b"]["y"] == pytest.approx(25, abs=1e-4)


def test_indexed_nonlinear_scipy():
    # min sum_i (w_i - t_i)^2  s.t. sum w = 1  ->  w = t + (1 - sum t)/n
    p = {
        "meta": {"solver": "scipy_slsqp"},
        "sets": {"assets": ["bonds", "stocks", "cash", "gold"]},
        "variables": [{"name": "w", "index": "assets", "lower": None, "upper": None}],
        "parameters": {"target": [0.4, 0.4, 0.1, 0.2]},
        "objective": {"expr": "sum((w[i] - target[i])**2 for i in assets)"},
        "constraints": [{"type": "eq", "expr": "sum(w) - 1"}],
    }
    r = solve(p)
    assert r["status"] == "optimal"
    assert list(r["variables"]["w"].values()) == pytest.approx([0.375, 0.375, 0.075, 0.175], abs=1e-5)


def test_comparison_filters_and_integer_sets():
    # assignment with no self-pairing: each person i mentors exactly one j != i, minimise distance
    p = {
        "meta": {"solver": "pulp_cbc"},
        "sets": {"people": 3},
        "variables": [{"name": "pair", "index": ["people", "people"], "type": "binary"}],
        "parameters": {"dist": [[0, 1, 5], [1, 0, 2], [5, 2, 0]]},
        "objective": {"expr": "sum(dist[i, j] * pair[i, j] for i in people for j in people if i != j)"},
        "constraints": [
            {"type": "eq", "expr": "sum(pair[i, j] for j in people if j != i) - 1", "forall": {"i": "people"}},
            {"type": "eq", "expr": "sum(pair[i, j] for i in people if i != j) - 1", "forall": {"j": "people"}},
            {"type": "eq", "expr": "pair[i, i]", "forall": {"i": "people"}},
            {"type": "ineq", "expr": "len(people) - sum(pair)"},
        ],
    }
    r = solve(p)
    assert r["status"] == "optimal"
    assert r["fun"] == pytest.approx(8)  # a 3-cycle: 1 + 2 + 5
    assert set(r["variables"]["pair"]) == {"0", "1", "2"}


def test_violated_rows_reported_for_infeasible_scipy():
    p = {
        "meta": {"solver": "scipy_slsqp"},
        "sets": {"k": ["lo", "hi"]},
        "variables": [{"name": "y", "index": "k", "lower": 0, "upper": 1}],
        "parameters": {"need": {"lo": 0.5, "hi": 3}},
        "objective": {"expr": "sum(y)"},
        "constraints": [{"type": "ineq", "expr": "y[i] - need[i]", "forall": {"i": "k"}, "name": "need"}],
    }
    r = solve(p)
    assert not r["success"]
    need = r["constraints"][0]
    assert need["violated_rows"] == ["hi"]


def test_flat_payload_still_normalizes_the_same_way():
    p = validate_payload({"meta": {"solver": "pulp"}, "variables": [{"name": "a"}, {"name": "b", "type": "integer"}],
                          "objective": "a + b"})
    assert p["n"] == 2 and p["flat"]["labels"] == ["a", "b"] and p["sets"] == {}


@pytest.mark.parametrize("change, fragment", [
    (lambda p: p["variables"][0].update(index=["nurses", "days"]), "unknown set(s): days"),
    (lambda p: p["constraints"][0].update(forall={"s": "weeks"}), "unknown set 'weeks'"),
    (lambda p: p["constraints"][0].update(forall={"cost": "shifts"}), "clashes"),
    (lambda p: p["constraints"][0].update(where="s > 0", forall=None), "only makes sense together with forall"),
    (lambda p: p.update(objective={"expr": "sum(cost[n] for n in cost)"}), "not a set"),
    (lambda p: p["parameters"].update(cost={"ann": 50, "bob": 42, "dan": 1}), "match no set"),
    (lambda p: p["parameters"].update(demand={"index": ["shifts"], "values": {"am": 2}}), "missing value"),
    (lambda p: p["parameters"].update(demand={"index": ["shifts"], "values": [1, 2]}), "shape [3]"),
    (lambda p: p["sets"].update(shifts=["am", "am"]), "duplicate labels"),
    (lambda p: p.update(initial_guess=[0.0] * 3), "9 scalar variables"),
])
def test_indexed_validation_errors(change, fragment):
    p = staffing()
    change(p)
    with pytest.raises(PayloadError) as e:
        validate_payload(p)
    assert fragment in " | ".join(e.value.errors)


def test_ambiguous_label_dict_needs_explicit_index():
    p = staffing()
    p["sets"]["backup_shifts"] = ["am", "pm", "night"]
    p["parameters"]["demand"] = {"am": 2, "pm": 1, "night": 1}
    with pytest.raises(PayloadError, match="several set"):
        validate_payload(p)
    p["parameters"]["demand"] = {"index": "shifts", "values": {"am": 2, "pm": 1, "night": 1}}
    assert validate_payload(p)["parameters"]["demand"] == [2.0, 1.0, 1.0]


def test_pulp_still_rejects_nonlinear_inside_generators():
    p = staffing()
    p["objective"] = {"expr": "sum(assign[n, s] * assign[n, s] for n in nurses for s in shifts)"}
    with pytest.raises(PayloadError, match="nonlinear"):
        solve(p)
