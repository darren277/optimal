"""Linear and mixed-integer linear programs via PuLP + CBC.

The deployed Lambda layer ships PuLP 2.9.x, which bundles a CBC binary. Layer zips
built on Windows lose the executable bit, so if the bundled binary isn't executable we
copy it to /tmp and chmod it before use. (PuLP 3+ no longer bundles CBC; if the layer
is ever upgraded, install ``highspy`` too and the HiGHS fallback below takes over.)
"""
import os
import shutil
import stat

import numpy as np

from chalicelib.expr import evaluate
from chalicelib.solvers.backends import PulpBackend
from chalicelib.solvers.common import build_env, make_result

DEFAULT_TIME_LIMIT_S = 25  # API Gateway gives up after 29s on synchronous calls
_TMP_CBC = "/tmp/cbc"


def _make_solver(pulp, options):
    time_limit = float(options.get("time_limit", DEFAULT_TIME_LIMIT_S))
    kwargs = {"msg": bool(options.get("verbose", False)), "timeLimit": time_limit}
    if "mip_gap" in options:
        kwargs["gapRel"] = float(options["mip_gap"])

    if hasattr(pulp, "PULP_CBC_CMD"):
        solver = pulp.PULP_CBC_CMD(**kwargs)
        if solver.available():
            return solver
        # PuLP tries to chmod its bundled binary at import; on a read-only layer (/opt) that
        # fails and PULP_CBC_CMD reports unavailable. Run a writable copy from /tmp instead.
        bundled = getattr(pulp.PULP_CBC_CMD, "pulp_cbc_path", None)
        if bundled and os.path.isfile(bundled):
            if not os.access(_TMP_CBC, os.X_OK):
                shutil.copyfile(bundled, _TMP_CBC)
                os.chmod(_TMP_CBC, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
            solver = pulp.COIN_CMD(path=_TMP_CBC, **kwargs)
            if solver.available():
                return solver

    highs = getattr(pulp, "HiGHS", None)
    if highs is not None and highs(msg=False).available():
        return highs(**kwargs)
    raise RuntimeError("no LP/MILP backend available (CBC binary missing and highspy not installed)")


def _status(pulp, prob):
    code = prob.status
    sol = getattr(prob, "sol_status", None)
    if code == pulp.LpStatusOptimal:
        if sol == pulp.LpSolutionIntegerFeasible:
            return "feasible", "Time/gap limit reached; returning best integer solution found"
        return "optimal", "Optimal solution found"
    if code == pulp.LpStatusInfeasible:
        return "infeasible", "Problem is infeasible"
    if code == pulp.LpStatusUnbounded:
        return "unbounded", "Problem is unbounded"
    if code == pulp.LpStatusNotSolved:
        return "not_solved", "Solver stopped before finding a solution (time limit?)"
    return "failed", f"Solver returned status {pulp.LpStatus.get(code, code)}"


def solve(problem):
    import pulp

    backend = PulpBackend()
    sense = pulp.LpMaximize if problem["meta"]["sense"] == "maximize" else pulp.LpMinimize
    name = "".join(ch if ch.isalnum() else "_" for ch in str(problem["meta"].get("problem_id") or "optimal"))
    prob = pulp.LpProblem(name, sense)

    cat = {"continuous": pulp.LpContinuous, "integer": pulp.LpInteger, "binary": pulp.LpBinary}
    lp_vars = [
        pulp.LpVariable(f"v{i}", lowBound=v["lower"], upBound=v["upper"], cat=cat[v["type"]])
        for i, v in enumerate(problem["variables"])
    ]
    env = build_env(problem, lp_vars, as_array=lambda xs: np.array(xs, dtype=object))

    objective = evaluate(problem["objective"]["expr"], env, backend)
    if isinstance(objective, np.ndarray):
        if objective.size != 1:
            raise ValueError("objective must evaluate to a scalar")
        objective = objective.reshape(()).item()
    prob += objective if isinstance(objective, (pulp.LpAffineExpression, pulp.LpVariable)) else pulp.LpAffineExpression(constant=float(objective))

    n_rows = 0
    for i, c in enumerate(problem["constraints"]):
        value = evaluate(c["expr"], env, backend)
        for j, row in enumerate(np.atleast_1d(np.asarray(value, dtype=object)).ravel().tolist()):
            if not isinstance(row, (pulp.LpAffineExpression, pulp.LpVariable)):
                row = pulp.LpAffineExpression(constant=float(row))
            label = f"c{i}_{j}"
            prob += (row >= 0, label) if c["type"] == "ineq" else (row == 0, label)
            n_rows += 1

    solver = _make_solver(pulp, problem.get("options", {}))
    prob.solve(solver)
    status, message = _status(pulp, prob)

    has_solution = status in ("optimal", "feasible") and all(v.varValue is not None for v in lp_vars)
    x = [v.varValue for v in lp_vars] if has_solution else None
    fun = pulp.value(prob.objective) if has_solution else None
    return make_result(
        problem,
        status=status,
        message=message,
        x=x,
        fun=fun,
        extra={
            "backend": type(solver).__name__,
            "rows": n_rows,
            "is_mip": any(v["type"] != "continuous" for v in problem["variables"]),
        },
    )
