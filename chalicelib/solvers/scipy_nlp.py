"""Continuous nonlinear programs via ``scipy.optimize.minimize(method="SLSQP")``.

Gradients and constraint Jacobians come from reverse-mode autodiff (``autodiff.Node``),
so each SLSQP step costs one evaluation instead of n+1 finite-difference evaluations.
If an expression can't be differentiated that way, that function falls back to
SciPy's finite differences.
"""
import numpy as np

from chalicelib.expr import ExpressionError, evaluate
from chalicelib.solvers import autodiff as ad
from chalicelib.solvers.backends import NumpyBackend
from chalicelib.solvers.common import FEASIBILITY_TOL, build_env, constraint_rows, make_result

# SLSQP exit codes -> normalized status
_SLSQP_STATUS = {0: "optimal", 4: "infeasible", 9: "iteration_limit"}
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


def _is_linear(problem):
    """True if every expression is linear in the variables (checked with the PuLP backend)."""
    try:
        import pulp

        from chalicelib.solvers.backends import PulpBackend
    except ImportError:
        return False
    try:
        lp_backend = PulpBackend()
        xs = np.array([pulp.LpVariable(f"v{i}") for i in range(problem["n"])], dtype=object)
        env = build_env(problem, xs, as_array=lambda a: a)
        evaluate(problem["objective"]["expr"], env, lp_backend)
        for c in problem["constraints"]:
            constraint_rows(problem, c, env, lp_backend)
        return True
    except Exception:  # noqa: BLE001 - nonlinear (or anything else): no hint
        return False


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
    f0 = f_numeric(x0)
    scale = 1.0
    if opts.get("scale_objective", True) and np.isfinite(f0) and abs(f0) > 1.0:
        scale = 1.0 / abs(f0)

    objective_autodiff = use_autodiff and autodiff_works(f_ad, x0)

    from scipy.optimize import minimize

    if objective_autodiff:
        def fun(x):
            value, grad = f_ad(x)
            return scale * value, scale * grad
        res = minimize(fun, x0, jac=True, method="SLSQP", bounds=bounds, constraints=constraints,
                       options=minimize_options)
    else:
        res = minimize(lambda x: scale * f_numeric(x), x0, method="SLSQP", bounds=bounds,
                       constraints=constraints, options=minimize_options)

    n_ad = sum(1 for c in constraints if "jac" in c)
    if objective_autodiff and n_ad == len(constraints):
        gradients = "autodiff"
    elif not objective_autodiff and n_ad == 0:
        gradients = "finite_differences"
    else:
        gradients = "mixed"

    status = _SLSQP_STATUS.get(int(res.status), "failed")
    result = make_result(
        problem,
        status=status,
        message=str(res.message),
        x=res.x,
        fun=sign * f_numeric(res.x),  # unscaled, in the requested sense
        nit=int(getattr(res, "nit", 0)),
        extra={"gradients": gradients},
    )
    # SLSQP occasionally reports success while still violating a constraint.
    if result["status"] == "optimal" and result.get("max_violation", 0.0) > FEASIBILITY_TOL * 100:
        result["status"] = "infeasible"
        result["success"] = False
        result["message"] += " (solution violates constraints; problem may be infeasible)"
    if result["status"] == "optimal":
        result["note"] = "SLSQP finds a local optimum; for non-convex problems try several initial_guess values."
    if _is_linear(problem):
        result["hint"] = ("This problem is linear: solver 'pulp_cbc' finds the exact global optimum and is much "
                          "faster; SLSQP can stop short of the optimum on linear programs.")
    return result
