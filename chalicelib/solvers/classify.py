"""
Exact, LLM-free classification of a validated problem.

Every expression is evaluated once with ``Degree`` stand-ins for the variables. A Degree only
tracks polynomial degree (0 constant, 1 linear, 2 quadratic, ... inf = non-polynomial), so the
same evaluator and ``forall`` expansion the solvers use tell us exactly what the problem is:

    LP, QP, QCQP, NLP and their mixed-integer forms MILP, MIQP, MIQCQP, MINLP.

Convexity is decided exactly where that's cheap and certain: an LP is convex, and a continuous
QP (linear constraints) is convex iff its constant Hessian is PSD (NSD when maximizing), which
the autodiff module gives us. Anything else reports ``convex: null`` rather than guessing.
"""
import math
import time

import numpy as np

from chalicelib.expr import evaluate
from chalicelib.solvers import autodiff as ad
from chalicelib.solvers.backends import NumpyBackend
from chalicelib.solvers.common import build_env, constraint_rows

INF = math.inf
MAX_HESSIAN_VARIABLES = 200  # n gradient evaluations; beyond this report convex: null
HESSIAN_TIME_BUDGET_S = 3.0  # dense QPs cost ~n^3; skip (convex: null) rather than eat the API timeout

_NAMES = {
    "LP": "Linear program",
    "QP": "Quadratic program (quadratic objective, linear constraints)",
    "QCQP": "Quadratically constrained quadratic program",
    "NLP": "Nonlinear program",
}


def _deg(v):
    return v.d if isinstance(v, Degree) else 0


class Degree:
    """Polynomial degree of an expression in the decision variables."""

    __slots__ = ("d",)

    def __init__(self, d):
        self.d = d

    def __add__(self, other):
        return Degree(max(self.d, _deg(other)))

    __radd__ = __sub__ = __rsub__ = __add__

    def __neg__(self):
        return self

    __pos__ = __neg__

    def __mul__(self, other):
        return Degree(self.d + _deg(other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return Degree(INF if _deg(other) > 0 else self.d)

    def __rtruediv__(self, other):
        return Degree(INF)

    def __pow__(self, other):
        if _deg(other) > 0:
            return Degree(INF)
        k = float(other.item() if hasattr(other, "item") else other)
        if k == int(k) and k >= 0:
            return Degree(self.d * int(k)) if k else Degree(0)
        return Degree(INF)

    def __rpow__(self, other):
        return Degree(INF)

    def _nonpoly(self):
        return Degree(INF)

    exp = log = log10 = sqrt = sin = cos = __abs__ = _nonpoly


def _degree_of(value):
    if isinstance(value, Degree):
        return value.d
    if isinstance(value, np.ndarray):
        return max((_degree_of(v) for v in value.flat), default=0)
    if isinstance(value, (list, tuple)):
        return max((_degree_of(v) for v in value), default=0)
    return 0


def _degrees(problem):
    backend = NumpyBackend()
    xs = np.empty(problem["n"], dtype=object)
    for i in range(problem["n"]):
        xs[i] = Degree(1)
    env = build_env(problem, xs, as_array=lambda a: a)
    objective = _degree_of(evaluate(problem["objective"]["expr"], env, backend))
    constraints = 0
    for c in problem["constraints"]:
        rows, _ = constraint_rows(problem, c, env, backend)
        constraints = max(constraints, _degree_of(rows))
    return objective, constraints


def _objective_hessian(problem):
    """Hessian of a quadratic objective: exact from autodiff gradients at 0 and the unit vectors."""
    n = problem["n"]
    backend = NumpyBackend()

    def grad(x):
        env = build_env(problem, ad.leaves(x), as_array=lambda a: a)
        return ad.gradient(evaluate(problem["objective"]["expr"], env, backend), n)

    started = time.perf_counter()
    g0 = grad(np.zeros(n))
    if (time.perf_counter() - started) * (n + 1) > HESSIAN_TIME_BUDGET_S:
        return None  # projected cost too high
    hessian = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        hessian[:, i] = grad(e) - g0
    return (hessian + hessian.T) / 2


def _convex_qp(problem):
    if problem["n"] > MAX_HESSIAN_VARIABLES:
        return None
    try:
        hessian = _objective_hessian(problem)
        if hessian is None:
            return None
        eig = np.linalg.eigvalsh(hessian)
    except Exception:  # noqa: BLE001 - e.g. an expression autodiff can't handle; don't guess
        return None
    tol = 1e-9 * max(1.0, float(np.max(np.abs(eig))))
    if problem["meta"]["sense"] == "maximize":
        return bool(np.all(eig <= tol))   # concave objective
    return bool(np.all(eig >= -tol))      # convex objective


def classify(problem):
    """Return the ``problem_class`` dict for a validated, normalized problem."""
    types = problem["flat"]["type"]
    n_integer = sum(t != "continuous" for t in types)
    integer = "none" if n_integer == 0 else ("all" if n_integer == len(types) else "some")
    binary_only = n_integer > 0 and all(t == "binary" for t in types if t != "continuous")

    try:
        obj_deg, con_deg = _degrees(problem)
    except Exception as e:  # noqa: BLE001 - classification must never break a solve
        return {"type": "unknown", "reason": f"{type(e).__name__}: {e}"}

    if obj_deg <= 1 and con_deg <= 1:
        base = "LP"
    elif obj_deg == 2 and con_deg <= 1:
        base = "QP"
    elif obj_deg <= 2 and con_deg == 2:
        base = "QCQP"
    else:
        base = "NLP"
    kind = ("MI" + base) if n_integer else base

    convex = None
    if not n_integer:
        if base == "LP":
            convex = True
        elif base == "QP":
            convex = _convex_qp(problem)

    if base == "LP":
        recommended = "pulp_cbc"
    elif n_integer:
        recommended = "scip"
    elif convex:
        recommended = "scipy_slsqp"  # convex: SLSQP's local optimum is the global one
    elif problem["n"] <= 1000:
        recommended = "scip"         # possibly non-convex: global search
    else:
        recommended = "scipy_slsqp"  # too large for global search in the time limit

    description = _NAMES[base]
    if n_integer:
        description = "Mixed-integer " + description[0].lower() + description[1:]
        if binary_only:
            description += " with binary decisions"
    if obj_deg == 0:
        description += "; constant objective, so this is a feasibility problem"

    def show(d):
        return "nonlinear" if d == INF else int(d)

    return {
        "type": kind,
        "description": description,
        "objective_degree": show(obj_deg),
        "constraint_degree": show(con_deg),
        "integer_variables": integer,
        "binary_only": binary_only,
        "convex": convex,
        "variables": problem["n"],
        "recommended_solver": recommended,
    }


def solver_hint(problem_class, solver):
    """A one-line suggestion when ``solver`` is a poor fit for the class, else None."""
    kind, recommended = problem_class.get("type"), problem_class.get("recommended_solver")
    scipy = solver.startswith("scipy_")
    if kind in (None, "unknown") or recommended == solver or (scipy and recommended == "scipy_slsqp"):
        return None
    if scipy and kind == "LP":
        return ("This problem is linear: solver 'pulp_cbc' finds the exact global optimum and is much "
                "faster; SLSQP can stop short of the optimum on linear programs.")
    if scipy and problem_class.get("convex") is False:
        return ("The objective is non-convex, so this is only a local optimum; solver 'scip' searches for the "
                "global one (or set options.multi_start to try several starting points).")
    if solver == "scip" and kind in ("LP", "MILP"):
        return "This problem is linear: solver 'pulp_cbc' gives the same global optimum, usually faster."
    if solver == "scip" and problem_class.get("convex"):
        return "This problem is convex: 'scipy_slsqp' reaches the same optimum and scales to larger models."
    return None
