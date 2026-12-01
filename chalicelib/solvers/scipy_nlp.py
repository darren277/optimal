"""Continuous nonlinear programs via ``scipy.optimize.minimize``.

Methods (``meta.solver``): ``scipy_slsqp`` (SLSQP, the default), ``scipy_trust_constr`` (interior point /
trust region; robust on harder constrained problems), ``scipy_lbfgsb`` (L-BFGS-B: bounds only, scales to
many variables). ``options.multi_start`` runs from several starting points and keeps the best feasible
result, which helps on non-convex problems too large for SCIP's global search.

Gradients and constraint Jacobians come from reverse-mode autodiff (``autodiff.Node``),
so each SLSQP step costs one evaluation instead of n+1 finite-difference evaluations.
If an expression can't be differentiated that way, that function falls back to
SciPy's finite differences.
"""
import time
import warnings

import numpy as np

from chalicelib.expr import ExpressionError, evaluate
from chalicelib.solvers import autodiff as ad
from chalicelib.solvers.backends import NumpyBackend
from chalicelib.solvers.common import FEASIBILITY_TOL, build_env, constraint_report, constraint_rows, make_result

METHODS = {"scipy_slsqp": "SLSQP", "scipy_trust_constr": "trust-constr", "scipy_lbfgsb": "L-BFGS-B"}
# exit codes -> normalized status, per method
_STATUS = {
    "SLSQP": {0: "optimal", 4: "infeasible", 9: "iteration_limit"},
    "trust-constr": {1: "optimal", 2: "optimal", 0: "iteration_limit"},
    "L-BFGS-B": {0: "optimal", 1: "iteration_limit"},
}
DEFAULT_MAXITER = {"SLSQP": 500, "trust-constr": 1000, "L-BFGS-B": 15000}
DEFAULT_TIME_LIMIT_S = 20  # multi-start budget; API Gateway times out at 29 s
MAX_STARTS = 100
_ARITHMETIC_ERRORS = (ZeroDivisionError, OverflowError, ValueError)


def _cached(fn):
    """Memoize the last x: SLSQP asks for value and Jacobian at the same point separately."""
    last = {}

    def wrapper(x):
        key = x.tobytes()
        if last.get("key") != key:
            last["key"], last["value"] = key, fn(x)
        return last["value"]

    return wrapper


def solve(problem):
    backend = NumpyBackend()
    flat = problem["flat"]
    n = problem["n"]
    sign = -1.0 if problem["meta"]["sense"] == "maximize" else 1.0
    objective = problem["objective"]["expr"]

    # --- numeric (finite-difference) versions ------------------------------------------
    def f_numeric(x):
        value = np.asarray(evaluate(objective, build_env(problem, x), backend), dtype=float)
        if value.size != 1:
            raise ValueError("objective must evaluate to a scalar")
        return sign * float(value.reshape(()))

    def rows_numeric(c):
        def fun(x):
            rows, _ = constraint_rows(problem, c, build_env(problem, x), backend)
            return np.asarray(rows, dtype=float)
        return fun

    # --- autodiff versions -------------------------------------------------------------
    def ad_env(x):
        return build_env(problem, ad.leaves(x), as_array=lambda a: a)

    def f_ad(x):
        try:
            out = evaluate(objective, ad_env(x), backend)
            return sign * ad.value_of(out), sign * ad.gradient(out, n)
        except ExpressionError:
            raise
        except _ARITHMETIC_ERRORS:
            return float("nan"), np.zeros(n)

    def rows_ad(c):
        def fun(x):
            try:
                rows, _ = constraint_rows(problem, c, ad_env(x), backend)
                values = np.array([ad.value_of(r) for r in rows], dtype=float)
                jac = np.vstack([ad.gradient(r, n) for r in rows]) if rows else np.zeros((0, n))
            except ExpressionError:
                raise
            except _ARITHMETIC_ERRORS:
                m = len(constraint_rows(problem, c, build_env(problem, x), backend)[0])
                return np.full(m, np.nan), np.zeros((m, n))
            return values, jac
        return _cached(fun)

    def autodiff_works(fn, x):
        """True if ``fn`` evaluates at x under autodiff. Expression errors are real errors; re-raise."""
        try:
            fn(x)
            return True
        except ExpressionError:
            raise
        except Exception:  # noqa: BLE001 - anything else: use finite differences for this function
            return False

    # --- starting point ----------------------------------------------------------------
    bounds = list(zip(flat["lower"], flat["upper"]))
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
    use_autodiff = bool(opts.get("autodiff", True))

    constraints = []
    for c in problem["constraints"]:
        numeric = rows_numeric(c)
        if numeric(x0).size == 0:  # a forall whose `where` filters out every row adds nothing
            continue
        if use_autodiff:
            both = rows_ad(c)
            if autodiff_works(both, x0):
                constraints.append({"type": c["type"], "fun": lambda x, b=both: b(x)[0],
                                    "jac": lambda x, b=both: b(x)[1]})
                continue
        constraints.append({"type": c["type"], "fun": numeric})

    minimize_options = {"maxiter": int(opts.get("maxiter", 500))}
    if "ftol" in opts:
        minimize_options["ftol"] = float(opts["ftol"])

    # Evaluate once up front (surfaces bad expressions early) and use the magnitude to
    # scale the objective: SLSQP's line search stalls ("Positive directional derivative")
    # when objective values are in the thousands.
    method = METHODS[problem["meta"]["solver"]]
    f0 = f_numeric(x0)
    scale = 1.0
    # Only SLSQP needs this; trust-constr then stops early on its step-size (xtol) test.
    if method == "SLSQP" and opts.get("scale_objective", True) and np.isfinite(f0) and abs(f0) > 1.0:
        scale = 1.0 / abs(f0)

    objective_autodiff = use_autodiff and autodiff_works(f_ad, x0)

    from scipy.optimize import BFGS, Bounds, NonlinearConstraint, minimize

    if method == "trust-constr":
        lo = [-np.inf if b is None else b for b, _ in bounds]
        hi = [np.inf if b is None else b for _, b in bounds]
        method_bounds = Bounds(lo, hi)
        method_constraints = [
            NonlinearConstraint(c["fun"], 0.0, np.inf if c["type"] == "ineq" else 0.0,
                                jac=c.get("jac", "2-point"), hess=BFGS())
            for c in constraints
        ]
        extra_kwargs = {"hess": BFGS()}
    else:
        method_bounds, method_constraints, extra_kwargs = bounds, constraints, {}
    if method == "L-BFGS-B":
        method_constraints = ()  # validation already rejected constraints

    minimize_options["maxiter"] = int(opts.get("maxiter", DEFAULT_MAXITER[method]))
    if method == "trust-constr":
        minimize_options.pop("ftol", None)  # trust-constr has no ftol
    if method != "SLSQP" and "gtol" in opts:
        minimize_options["gtol"] = float(opts["gtol"])

    def run(start):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # trust-constr's BFGS emits noisy "delta_grad == 0" warnings
            if objective_autodiff:
                def fun(x):
                    value, grad = f_ad(x)
                    return scale * value, scale * grad
                return minimize(fun, start, jac=True, method=method, bounds=method_bounds,
                                constraints=method_constraints, options=minimize_options, **extra_kwargs)
            if method == "trust-constr":
                extra = {"jac": "2-point", **extra_kwargs}
            else:
                extra = {}
            return minimize(lambda x: scale * f_numeric(x), start, method=method, bounds=method_bounds,
                            constraints=method_constraints, options=minimize_options, **extra)

    # --- (multi-)start ---------------------------------------------------------------------
    n_starts = int(opts.get("multi_start", 1))
    rng = np.random.default_rng(opts.get("seed"))
    time_limit = float(opts.get("time_limit", DEFAULT_TIME_LIMIT_S))

    def random_start():
        point = []
        for (lo_b, hi_b), base in zip(bounds, x0):
            if lo_b is not None and hi_b is not None:
                point.append(rng.uniform(lo_b, hi_b))
            else:
                v = base + rng.normal(0.0, max(1.0, abs(base)))
                if lo_b is not None:
                    v = max(v, lo_b)
                if hi_b is not None:
                    v = min(v, hi_b)
                point.append(v)
        return np.asarray(point)

    started = time.perf_counter()
    candidates = []  # (feasible, value in minimization sense, start index, res)
    for k in range(n_starts):
        if k and time.perf_counter() - started > time_limit:
            break
        res = run(x0 if k == 0 else random_start())
        _, violation = constraint_report(problem, res.x)
        value = sign * f_numeric(res.x)  # minimization sense
        candidates.append((violation <= FEASIBILITY_TOL * 100, value if np.isfinite(value) else np.inf, k, res))
    feasible = [c for c in candidates if c[0]]
    best = min(feasible or candidates, key=lambda c: c[1])
    res = best[3]

    n_ad = sum(1 for c in constraints if "jac" in c)
    if objective_autodiff and n_ad == len(constraints):
        gradients = "autodiff"
    elif not objective_autodiff and n_ad == 0:
        gradients = "finite_differences"
    else:
        gradients = "mixed"

    extra = {"gradients": gradients, "method": method}
    if n_starts > 1:
        optima = []
        for c in sorted(feasible, key=lambda c: c[1]):
            if not optima or abs(c[1] - optima[-1]) > 1e-6 * max(1.0, abs(c[1])):
                optima.append(c[1])
        extra["multi_start"] = {
            "starts": len(candidates), "requested": n_starts, "best_start": best[2],
            "feasible_starts": len(feasible), "distinct_local_optima": len(optima),
            "local_optima": [sign * v for v in optima[:10]],  # in the requested sense, best first
        }
        if len(candidates) < n_starts:
            extra["multi_start"]["stopped"] = f"time limit of {time_limit:g}s reached"

    status = _STATUS[method].get(int(res.status), "failed")
    message = str(res.message)
    if method == "trust-constr" and int(res.status) == 2:
        # Stopped because steps got tiny, not because the optimality test passed: only call it optimal
        # if the first-order optimality measure is actually small.
        if getattr(res, "optimality", np.inf) > 1e-6 * max(1.0, abs(float(res.fun))):
            status = "feasible"
            message += " (stopped on step size; optimality not confirmed)"
    result = make_result(
        problem,
        status=status,
        message=message,
        x=res.x,
        fun=sign * f_numeric(res.x),  # unscaled, in the requested sense
        nit=int(getattr(res, "nit", 0) or 0),
        extra=extra,
    )
    # Local methods occasionally report success while still violating a constraint.
    if result["status"] == "optimal" and result.get("max_violation", 0.0) > FEASIBILITY_TOL * 100:
        result["status"] = "infeasible"
        result["success"] = False
        result["message"] += " (solution violates constraints; problem may be infeasible)"
    if result["status"] == "optimal":
        result["note"] = (f"{method} finds a local optimum; for non-convex problems use options.multi_start "
                          f"or solver 'scip' for a global search.")
    return result
