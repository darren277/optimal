"""Helpers shared by solver implementations."""
import itertools
from collections import ChainMap

import numpy as np

from chalicelib.expr import IndexSet, evaluate
from chalicelib.solvers.backends import NumpyBackend

FEASIBILITY_TOL = 1e-6
MAX_REPORTED_VIOLATIONS = 20


def build_env(problem, x, as_array=np.asarray):
    """
    Expression environment: parameters, sets, the flat vector ``x`` and every variable block by name
    (scalars for unindexed variables, arrays shaped by their index sets otherwise).
    """
    static = problem.get("_static_env")
    if static is None:  # parameters and sets never change between evaluations; convert them once
        static = {}
        for k, v in problem["parameters"].items():
            arr = np.asarray(v, dtype=float)
            static[k] = float(arr) if arr.ndim == 0 else arr  # scalars stay scalars
        for name, labels in problem.get("sets", {}).items():
            static[name] = IndexSet(name, labels)
        problem["_static_env"] = static
    env = dict(static)
    flat = as_array(x)
    env["x"] = flat
    for b in problem["variables"]:
        start = b["offset"]
        if b["index"]:
            env[b["name"]] = flat[start:start + b["size"]].reshape(b["shape"])
        else:
            env[b["name"]] = flat[start]
    return env


def constraint_rows(problem, constraint, env, backend):
    """
    Evaluate one constraint entry, expanding ``forall``/``where``. Returns ``(values, labels)`` where
    ``values`` is a flat list (one per row) and ``labels`` names the forall binding of each row (or None).
    """
    forall = constraint.get("forall") or []
    if not forall:
        value = evaluate(constraint["expr"], env, backend)
        rows = np.atleast_1d(np.asarray(value, dtype=object)).ravel().tolist()
        return rows, [None] * len(rows)

    sets = problem["sets"]
    loop_vars = [var for var, _ in forall]
    domains = [sets[s] for _, s in forall]
    values, labels = [], []
    for combo in itertools.product(*[range(len(d)) for d in domains]):
        scope = ChainMap(dict(zip(loop_vars, combo)), env)
        if constraint.get("where") and not bool(evaluate(constraint["where"], scope, backend)):
            continue
        value = evaluate(constraint["expr"], scope, backend)
        rows = np.atleast_1d(np.asarray(value, dtype=object)).ravel().tolist()
        label = ",".join(str(domains[k][i]) for k, i in enumerate(combo))
        values.extend(rows)
        labels.extend([label] * len(rows))
    return values, labels


def constraint_report(problem, x):
    """Evaluate every constraint at ``x`` with NumPy and flag violations."""
    backend = NumpyBackend()
    env = build_env(problem, np.asarray(x, dtype=float))
    report, worst = [], 0.0
    for i, c in enumerate(problem["constraints"]):
        rows, labels = constraint_rows(problem, c, env, backend)
        value = np.asarray(rows, dtype=float)
        if c["type"] == "ineq":
            per_row = np.maximum(-value, 0.0)
        else:
            per_row = np.abs(value)
        violation = float(per_row.max()) if value.size else 0.0
        worst = max(worst, violation)
        entry = {
            "index": i,
            "type": c["type"],
            "value": value.tolist() if value.size != 1 else float(value[0]),
            "violation": violation,
            "satisfied": violation <= FEASIBILITY_TOL,
        }
        if c.get("name"):
            entry["name"] = c["name"]
        if c.get("forall"):
            entry["rows"] = len(rows)
            entry["labels"] = labels
            bad = [labels[j] for j in np.flatnonzero(per_row > FEASIBILITY_TOL)[:MAX_REPORTED_VIOLATIONS]]
            if bad:
                entry["violated_rows"] = bad
        report.append(entry)
    return report, worst


def _nested(values, index, sets):
    """Reshape a flat run of values into nested dicts keyed by set labels."""
    if not index:
        return values[0]
    labels = sets[index[0]]
    stride = len(values) // len(labels)
    return {str(l): _nested(values[k * stride:(k + 1) * stride], index[1:], sets) for k, l in enumerate(labels)}


def make_result(problem, *, status, message, x=None, fun=None, nit=None, extra=None):
    result = {
        "problem_id": problem["meta"].get("problem_id"),
        "solver": problem["meta"]["solver"],
        "sense": problem["meta"]["sense"],
        "status": status,
        "success": status == "optimal",
        "message": message,
        "fun": None if fun is None else float(fun),
        "x": None,
        "variables": None,
        "nit": nit,
    }
    if x is not None:
        xs = [float(v) for v in x]
        for i, vtype in enumerate(problem["flat"]["type"]):
            if vtype in ("integer", "binary"):
                xs[i] = float(round(xs[i]))
        result["x"] = xs
        result["variables"] = {
            b["name"]: _nested(xs[b["offset"]:b["offset"] + b["size"]], b["index"], problem.get("sets", {}))
            for b in problem["variables"]
        }
        report, worst = constraint_report(problem, xs)
        result["constraints"] = report
        result["max_violation"] = worst
    if extra:
        result.update(extra)
    return result


def nest_by_block(problem, flat_values):
    """Flat per-variable values -> {block name: scalar or nested-by-label dict}, like result["variables"]."""
    return {b["name"]: _nested(list(flat_values[b["offset"]:b["offset"] + b["size"]]), b["index"], problem.get("sets", {}))
            for b in problem["variables"]}


def attach_sensitivity(result, problem, shadow_rows, reduced_costs):
    """
    Add LP sensitivity to a result.

    shadow_rows[i] lists, for constraint entry i, each row's change in the optimal objective if that row is
    relaxed by one unit (expr >= -1 instead of expr >= 0; expr == -1 for equalities). reduced_costs is the
    objective change per unit increase of each (flat) variable from its optimal value.
    """
    def clean(v):
        return 0.0 if v is None or abs(v) < 1e-12 else float(v)

    for entry, rows in zip(result.get("constraints") or [], shadow_rows):
        prices = [clean(v) for v in rows]
        entry["shadow_price"] = prices[0] if len(prices) == 1 else prices
    result["reduced_costs"] = nest_by_block(problem, [clean(v) for v in reduced_costs])
    result["sensitivity"] = ("shadow_price: objective change if a constraint is relaxed by one unit; reduced_costs: "
                             "objective change per unit increase of a variable. Valid for small changes around "
                             "this optimum (LPs only).")
