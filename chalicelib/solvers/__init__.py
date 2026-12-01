"""
Solver registry. ``solve(payload)`` validates the payload, picks the engine named in
``meta.solver`` and returns a JSON-serializable result dict.

Result shape (all solvers)::

    {
      "problem_id": ..., "solver": "pulp_cbc", "sense": "minimize",
      "status": "optimal" | "feasible" | "infeasible" | "unbounded" | "iteration_limit" | "not_solved" | "failed",
      "success": true,              # status == "optimal"
      "message": "...",             # solver's own message
      "fun": 123.4,                 # objective value in the requested sense
      "x": [...], "variables": {"x0": ...},
      "constraints": [{"index": 0, "type": "ineq", "value": ..., "violation": 0.0, "satisfied": true}],
      "max_violation": 0.0, "nit": 12, "runtime_ms": 31.2,
      "problem_class": {"type": "MILP", "description": "...", "objective_degree": 1, "constraint_degree": 1,
                        "integer_variables": "some", "binary_only": true, "convex": null,
                        "variables": 9, "recommended_solver": "pulp_cbc"},
      "hint": "..."                 # only when the chosen solver is a poor fit for the class
    }
"""
import time

from chalicelib.expr import ExpressionError, NonLinearError
from chalicelib.schema import PayloadError, validate_payload

SOLVER_INFO = {
    "scipy_slsqp": {
        "description": "Continuous nonlinear programming (SciPy SLSQP). Local optimum; supports exp/log/sqrt/quad etc.",
        "variable_types": ["continuous"],
        "linear_only": False,
        "aliases": ["scipy", "slsqp"],
        "options": {"maxiter": "int, default 500", "ftol": "float", "scale_objective": "bool, default true",
                    "multi_start": "int 1-100: extra random starts within bounds, best feasible kept",
                    "seed": "int, for reproducible multi-start", "time_limit": "seconds for multi-start, default 20"},
    },
    "scipy_trust_constr": {
        "description": "Continuous nonlinear programming (SciPy trust-constr, interior point / trust region). "
                       "Local optimum; often more robust than SLSQP on hard constrained problems.",
        "variable_types": ["continuous"],
        "linear_only": False,
        "aliases": ["trust-constr", "trust_constr"],
        "options": {"maxiter": "int, default 1000", "gtol": "float", "multi_start": "as scipy_slsqp",
                    "seed": "int", "time_limit": "seconds, default 20"},
    },
    "scipy_lbfgsb": {
        "description": "Bound-constrained nonlinear optimization (SciPy L-BFGS-B): no constraints, only variable "
                       "bounds; scales to many thousands of variables. Local optimum.",
        "variable_types": ["continuous"],
        "linear_only": False,
        "aliases": ["lbfgsb", "l-bfgs-b"],
        "options": {"maxiter": "int, default 15000", "gtol": "float", "multi_start": "as scipy_slsqp",
                    "seed": "int", "time_limit": "seconds, default 20"},
    },
    "pulp_cbc": {
        "description": "Linear and mixed-integer linear programming (PuLP + CBC). Global optimum.",
        "variable_types": ["continuous", "integer", "binary"],
        "linear_only": True,
        "aliases": ["pulp", "cbc"],
        "options": {"time_limit": "seconds, default 25", "mip_gap": "relative gap, e.g. 0.01", "verbose": "bool"},
    },
    "graph": {
        "description": "Shortest paths in a weighted graph: dijkstra, bellman_ford (negative weights, cycle "
                       "detection), astar (node coordinates) or bfs; 'auto' picks. Exact.",
        "variable_types": [],
        "linear_only": False,
        "aliases": ["shortest_path", "dijkstra", "bellman_ford", "astar", "bfs"],
        "payload": {"graph": {"directed": "bool, default true", "nodes": "ids or {id, x, y} / {id, lat, lon}",
                              "edges": "[from, to, weight] or {from, to, weight}", "adjacency": "{node: {nbr: weight}}"},
                    "source": "node", "target": "node, list of nodes, or omitted for all",
                    "meta.algorithm": "auto | dijkstra | bellman_ford | astar | bfs"},
        "options": {"heuristic": "euclidean | manhattan | haversine (km)", "heuristic_scale": "float, default 1",
                    "include_paths": "bool; default true for targets or graphs up to 1000 nodes"},
    },
    "scip": {
        "description": "LP, MILP, nonlinear and mixed-integer nonlinear programming (SCIP). Global optimum, "
                       "including non-convex problems; slower than pulp_cbc on purely linear models and than "
                       "scipy_slsqp on large smooth ones.",
        "variable_types": ["continuous", "integer", "binary"],
        "linear_only": False,
        "aliases": ["pyscipopt", "scip_minlp"],
        "options": {"time_limit": "seconds, default 25", "mip_gap": "relative gap, e.g. 0.01", "verbose": "bool"},
    },
}

__all__ = ["solve", "PayloadError", "NonLinearError", "SOLVER_INFO", "validate_payload"]


def _engine(name):
    if name.startswith("scipy_"):
        from chalicelib.solvers import scipy_nlp
        return scipy_nlp.solve
    if name == "pulp_cbc":
        from chalicelib.solvers import pulp_lp
        return pulp_lp.solve
    if name == "scip":
        from chalicelib.solvers import scip_minlp
        return scip_minlp.solve
    raise PayloadError([f"unknown solver {name!r}"])


def solve(payload):
    """Validate and solve. Raises ``PayloadError`` for problems the caller should fix."""
    problem = validate_payload(payload)
    if problem.get("kind") == "graph":
        from chalicelib import graph
        return graph.solve(problem)
    started = time.perf_counter()
    try:
        result = _engine(problem["meta"]["solver"])(problem)
    except ExpressionError as e:  # includes NonLinearError
        raise PayloadError([f"{e}"]) from None
    except (ValueError, IndexError, ZeroDivisionError, KeyError, TypeError) as e:
        # Shape mismatches, bad indices, using a set as a number, etc. are the caller's to fix.
        raise PayloadError([f"could not evaluate problem: {type(e).__name__}: {e}"]) from None
    result["runtime_ms"] = round((time.perf_counter() - started) * 1000, 2)

    from chalicelib.solvers.classify import classify, solver_hint
    result["problem_class"] = classify(problem)
    hint = solver_hint(result["problem_class"], problem["meta"]["solver"])
    if hint:
        result["hint"] = hint
    return result
