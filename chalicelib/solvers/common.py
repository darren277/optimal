"""Helpers shared by solver implementations."""
import numpy as np

from chalicelib.expr import evaluate
from chalicelib.solvers.backends import NumpyBackend

FEASIBILITY_TOL = 1e-6


def build_env(problem, x, as_array=np.asarray):
    """Expression environment: parameters, the vector ``x`` and each variable by name."""
    env = {k: np.asarray(v, dtype=float) for k, v in problem["parameters"].items()}
    # Scalars stay scalars so ``budget - dot(c, x)`` isn't a 0-d array.
    env = {k: (float(v) if v.ndim == 0 else v) for k, v in env.items()}
    env["x"] = as_array(x)
    for i, var in enumerate(problem["variables"]):
        env[var["name"]] = env["x"][i]
    return env


def constraint_report(problem, x):
    """Evaluate every constraint at ``x`` with NumPy and flag violations."""
    backend = NumpyBackend()
    env = build_env(problem, np.asarray(x, dtype=float))
    report, worst = [], 0.0
    for i, c in enumerate(problem["constraints"]):
        value = np.atleast_1d(np.asarray(evaluate(c["expr"], env, backend), dtype=float))
        if c["type"] == "ineq":
            violation = float(np.max(np.maximum(-value, 0.0))) if value.size else 0.0
        else:
            violation = float(np.max(np.abs(value))) if value.size else 0.0
        worst = max(worst, violation)
        entry = {
            "index": i,
            "type": c["type"],
            "value": value.tolist() if value.size > 1 else float(value[0]),
            "violation": violation,
            "satisfied": violation <= FEASIBILITY_TOL,
        }
        if c.get("name"):
            entry["name"] = c["name"]
        report.append(entry)
    return report, worst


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
        for i, var in enumerate(problem["variables"]):
            if var["type"] in ("integer", "binary"):
                xs[i] = float(round(xs[i]))
        result["x"] = xs
        result["variables"] = {var["name"]: xs[i] for i, var in enumerate(problem["variables"])}
        report, worst = constraint_report(problem, xs)
        result["constraints"] = report
        result["max_violation"] = worst
    if extra:
        result.update(extra)
    return result
