"""Continuous nonlinear programs via ``scipy.optimize.minimize(method="SLSQP")``."""
import numpy as np

from chalicelib.expr import evaluate
from chalicelib.solvers.backends import NumpyBackend
from chalicelib.solvers.common import FEASIBILITY_TOL, build_env, make_result

# SLSQP exit codes -> normalized status
_SLSQP_STATUS = {0: "optimal", 4: "infeasible", 9: "iteration_limit"}


def solve(problem):
    backend = NumpyBackend()
    variables = problem["variables"]
    n = len(variables)
    sign = -1.0 if problem["meta"]["sense"] == "maximize" else 1.0
    objective = problem["objective"]["expr"]

    def f(x):
        value = np.asarray(evaluate(objective, build_env(problem, x), backend), dtype=float)
        if value.size != 1:
            raise ValueError("objective must evaluate to a scalar")
        return sign * float(value.reshape(()))

    constraints = []
    for c in problem["constraints"]:
        constraints.append({
            "type": c["type"],
            "fun": lambda x, expr=c["expr"]: np.atleast_1d(
                np.asarray(evaluate(expr, build_env(problem, x), backend), dtype=float)
            ),
        })

    bounds = [(v["lower"], v["upper"]) for v in variables]
    x0 = problem.get("initial_guess")
    if x0 is None:
        # Start inside the box: midpoint when both bounds are finite, else the finite bound, else 1.
        x0 = []
        for lo, hi in bounds:
            if lo is not None and hi is not None:
                x0.append((lo + hi) / 2.0)
            elif lo is not None:
                x0.append(lo + 1.0)
            elif hi is not None:
                x0.append(hi - 1.0)
            else:
                x0.append(1.0)
    x0 = np.asarray(x0, dtype=float)

    opts = problem.get("options", {})
    minimize_options = {"maxiter": int(opts.get("maxiter", 500))}
    if "ftol" in opts:
        minimize_options["ftol"] = float(opts["ftol"])

    # Evaluate once up front (surfaces bad expressions early) and use the magnitude to
    # scale the objective: SLSQP's line search stalls ("Positive directional derivative")
    # when objective values are in the thousands.
    f0 = f(x0)
    scale = 1.0
    if opts.get("scale_objective", True) and np.isfinite(f0) and abs(f0) > 1.0:
        scale = 1.0 / abs(f0)

    from scipy.optimize import minimize

    res = minimize(lambda x: scale * f(x), x0, method="SLSQP", bounds=bounds, constraints=constraints, options=minimize_options)

    status = _SLSQP_STATUS.get(int(res.status), "failed")
    result = make_result(
        problem,
        status=status,
        message=str(res.message),
        x=res.x,
        fun=sign * f(res.x),  # unscaled, in the requested sense
        nit=int(getattr(res, "nit", 0)),
    )
    # SLSQP occasionally reports success while still violating a constraint.
    if result["status"] == "optimal" and result.get("max_violation", 0.0) > FEASIBILITY_TOL * 100:
        result["status"] = "infeasible"
        result["success"] = False
        result["message"] += " (solution violates constraints; problem may be infeasible)"
    if result["status"] == "optimal":
        result["note"] = "SLSQP finds a local optimum; for non-convex problems try several initial_guess values."
    return result
