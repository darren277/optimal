"""LP, MILP, NLP and MINLP via SCIP (``pyscipopt``), solved to global optimality.

SCIP handles integer/binary variables and nonlinear terms together, and uses spatial
branch-and-bound on non-convex problems, so ``optimal`` here means globally optimal (within
``mip_gap``), unlike SLSQP's local optimum. ``dual_bound`` and ``gap`` in the result show how
far the best solution could be from the true optimum when a limit stops the search early.

SCIP needs a linear objective; a nonlinear one is moved into a constraint on an auxiliary
variable (epigraph form): minimize t  s.t.  t >= f(x).
"""
import numpy as np

from chalicelib.expr import evaluate
from chalicelib.solvers.backends import NumpyBackend, ScipBackend
from chalicelib.solvers.common import FEASIBILITY_TOL, attach_sensitivity, build_env, constraint_rows, make_result

DEFAULT_TIME_LIMIT_S = 25  # API Gateway gives up after 29s on synchronous calls

# Statuses where SCIP stopped early; with a solution in hand that's "feasible", otherwise "not_solved".
_LIMIT_STATUSES = {"timelimit", "gaplimit", "nodelimit", "totalnodelimit", "stallnodelimit", "memlimit",
                   "sollimit", "bestsollimit", "restartlimit", "userinterrupt"}


def _is_linear(expr, scip):
    return isinstance(expr, scip.Expr) and expr.degree() <= 1


def solve(problem):
    import pyscipopt

    backend = ScipBackend()
    flat = problem["flat"]
    opts = problem.get("options", {})

    model = pyscipopt.Model(str(problem["meta"].get("problem_id") or "optimal"))
    if not opts.get("verbose"):
        model.hideOutput()
    model.setParam("limits/time", float(opts.get("time_limit", DEFAULT_TIME_LIMIT_S)))
    if "mip_gap" in opts:
        model.setParam("limits/gap", float(opts["mip_gap"]))

    vtype = {"continuous": "C", "integer": "I", "binary": "B"}
    xs = np.empty(problem["n"], dtype=object)
    for i, (lo, hi, t) in enumerate(zip(flat["lower"], flat["upper"], flat["type"])):
        # pyscipopt's lb defaults to 0; None means -infinity, which is what an unbounded variable needs.
        xs[i] = model.addVar(name=f"v{i}", vtype=vtype[t], lb=lo, ub=hi)
    env = build_env(problem, xs, as_array=lambda a: a)

    # --- constraints -------------------------------------------------------------------
    n_rows, constant_violation = 0, None
    row_cons = []        # per constraint entry: SCIP constraint objects (None for constant rows)
    all_linear = True
    for i, c in enumerate(problem["constraints"]):
        rows, labels = constraint_rows(problem, c, env, backend)
        row_cons.append([])
        for j, row in enumerate(rows):
            row = backend._plain(row)
            if not backend._is_expr(row):
                # Constant row (no variables): either always true or the problem is infeasible.
                value = float(row)
                bad = value < -FEASIBILITY_TOL if c["type"] == "ineq" else abs(value) > FEASIBILITY_TOL
                if bad and constant_violation is None:
                    where = f" [{labels[j]}]" if labels[j] else ""
                    constant_violation = f"constraint {c.get('name') or i}{where} is {value:g} regardless of the variables"
                row_cons[-1].append(None)
                continue
            all_linear = all_linear and _is_linear(row, pyscipopt)
            cons = row >= 0 if c["type"] == "ineq" else row == 0
            row_cons[-1].append(model.addCons(cons, name=f"c{i}_{j}"))
            n_rows += 1

    if constant_violation:
        return make_result(problem, status="infeasible", message=f"Problem is infeasible: {constant_violation}",
                           extra={"rows": n_rows})

    # --- objective ---------------------------------------------------------------------
    sense = "maximize" if problem["meta"]["sense"] == "maximize" else "minimize"
    objective = backend._plain(evaluate(problem["objective"]["expr"], env, backend))
    if isinstance(objective, np.ndarray):
        if objective.size != 1:
            raise ValueError("objective must evaluate to a scalar")
        objective = backend._plain(objective.reshape(()).item())
    epigraph = False
    if not backend._is_expr(objective):
        pass  # constant objective: a pure feasibility problem
    elif _is_linear(objective, pyscipopt):
        model.setObjective(objective, sense)
    else:
        epigraph = True
        t = model.addVar(name="objective_epigraph", lb=None, ub=None)
        model.addCons(t >= objective if sense == "minimize" else t <= objective, name="objective")
        model.setObjective(t, sense)

    is_lp = (all_linear and not epigraph and all(t == "continuous" for t in flat["type"]))
    if is_lp:
        # LP duals are only available when SCIP solves the original LP (no presolve/propagation rewriting it).
        model.setPresolve(pyscipopt.SCIP_PARAMSETTING.OFF)
        model.setHeuristics(pyscipopt.SCIP_PARAMSETTING.OFF)
        model.disablePropagation()

    model.optimize()

    scip_status = model.getStatus()
    has_solution = model.getNSols() > 0
    if scip_status == "optimal":
        status, message = "optimal", "Globally optimal solution found"
    elif scip_status == "infeasible":
        status, message = "infeasible", "Problem is infeasible"
    elif scip_status == "unbounded":
        status, message = "unbounded", "Problem is unbounded"
    elif scip_status == "inforunbd":
        status, message = "infeasible", "Problem is infeasible or unbounded (SCIP could not tell which)"
    elif scip_status in _LIMIT_STATUSES and has_solution:
        status, message = "feasible", f"Stopped at {scip_status}; returning the best solution found"
    elif scip_status in _LIMIT_STATUSES:
        status, message = "not_solved", f"Stopped at {scip_status} before finding a solution"
    else:
        status, message = "failed", f"SCIP returned status {scip_status}"

    x = fun = None
    extra = {"rows": n_rows, "is_mip": any(t != "continuous" for t in flat["type"]),
             "nonlinear_objective": epigraph, "scip_status": scip_status, "nodes": int(model.getNNodes())}
    if has_solution and status in ("optimal", "feasible"):
        sol = model.getBestSol()
        x = [model.getSolVal(sol, v) for v in xs]
        numpy_env = build_env(problem, np.asarray(x, dtype=float))
        fun = float(np.asarray(evaluate(problem["objective"]["expr"], numpy_env, NumpyBackend()), dtype=float))
        gap = model.getGap()
        extra["gap"] = None if not np.isfinite(gap) else float(gap)
        dual = model.getDualbound()
        extra["dual_bound"] = None if not np.isfinite(dual) else float(dual)
    result = make_result(problem, status=status, message=message, x=x, fun=fun, extra=extra)
    if is_lp and status == "optimal":
        # Empirically (checked by re-solving in tests): relaxation value = -dual when minimizing, +dual when
        # maximizing; reduced costs are already "objective change per unit increase".
        sign = 1.0 if sense == "maximize" else -1.0
        shadow = [[sign * model.getDualsolLinear(cons) if cons is not None else 0.0 for cons in conss]
                  for conss in row_cons]
        attach_sensitivity(result, problem, shadow, [model.getVarRedcost(v) for v in xs])
    return result
