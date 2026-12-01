"""Shared helpers for the CP-SAT problem types (roster, schedule). Validation helpers are pure Python."""
import math

DEFAULT_TIME_LIMIT_S = 20  # API Gateway times out at 29 s
MAX_TIME_LIMIT_S = 25
DEFAULT_WORKERS = 8


class CpPayloadError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def label(v):
    return v if isinstance(v, (str, int)) and not isinstance(v, bool) else None


def check_options(options, errors):
    if not isinstance(options, dict):
        errors.append("options must be an object")
        return {}
    tl = options.get("time_limit", DEFAULT_TIME_LIMIT_S)
    if not is_number(tl) or tl <= 0:
        errors.append("options.time_limit must be a positive number of seconds")
    elif tl > MAX_TIME_LIMIT_S:
        errors.append(f"options.time_limit can be at most {MAX_TIME_LIMIT_S} s (API Gateway times out at 29 s)")
    workers = options.get("workers")
    if workers is not None and (not is_int(workers) or not 1 <= workers <= 16):
        errors.append("options.workers must be an integer from 1 to 16")
    return options


def make_solver(options):
    from ortools.sat.python import cp_model

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(options.get("time_limit", DEFAULT_TIME_LIMIT_S))
    # 8 workers even on Lambda's 1-2 vCPUs: CP-SAT only includes its LP-based bounding subsolvers in the
    # portfolio at higher worker counts. With 1-4 workers a small roster found its optimum instantly but
    # spent the whole time limit unable to prove it (bound stuck at 18 vs 33); with 8 it was proven in 0.05 s.
    solver.parameters.num_workers = int(options.get("workers") or DEFAULT_WORKERS)
    if options.get("seed") is not None:
        solver.parameters.random_seed = int(options["seed"])
    return solver


def status_of(solver, code):
    """CP-SAT status -> (status, success, message)."""
    from ortools.sat.python import cp_model

    if code == cp_model.OPTIMAL:
        return "optimal", True, "Optimal solution found"
    if code == cp_model.FEASIBLE:
        return "feasible", False, ("Time limit reached; returning the best solution found (see objective_bound "
                                   "and gap for how far from optimal it could be; raise options.time_limit up to 25 s)")
    if code == cp_model.INFEASIBLE:
        return "infeasible", False, "No solution satisfies all the hard constraints"
    if code == cp_model.MODEL_INVALID:
        return "failed", False, "CP-SAT rejected the model as invalid"
    return "not_solved", False, "Time limit reached before any solution was found"


def stats(solver):
    return {"wall_time_s": round(solver.WallTime(), 3), "branches": int(solver.NumBranches()),
            "conflicts": int(solver.NumConflicts())}


def bound_fields(solver, code, scale=1.0):
    """For a time-limited (FEASIBLE) result: the proven bound on the objective and the relative gap."""
    from ortools.sat.python import cp_model

    if code != cp_model.FEASIBLE:
        return {}
    value, bound = solver.ObjectiveValue(), solver.BestObjectiveBound()
    gap = abs(value - bound) / max(1e-9, abs(value)) if value else 0.0
    return {"objective_bound": bound / scale, "gap": round(gap, 4)}
