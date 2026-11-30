"""
Payload validation for ``POST /optimize``.

Pure Python on purpose (no NumPy/pydantic), so the API Lambda can reject bad
payloads with a 400 before paying for a solver Lambda invocation.

The payload shape is the one ``amt_nano.services.optimal.OptimalSchema`` sends::

    {
      "meta": {"problem_id": "...", "solver": "scipy_slsqp" | "pulp_cbc", "sense": "minimize" | "maximize"},
      "variables": [{"name": "x0", "lower": 0, "upper": 10, "type": "continuous"}, ...],
      "parameters": {"cost": [1.0, 2.0], "A": [[1, 2], [3, 4]], "budget": 100},
      "objective": {"expr": "dot(cost, x)"},
      "constraints": [{"type": "ineq", "expr": "budget - dot(cost, x)"}, ...],
      "initial_guess": [1.0, 1.0],          # optional, SciPy only
      "options": {"maxiter": 500}           # optional, solver-specific
    }

Constraint convention (same as SciPy): ``ineq`` means ``expr >= 0``; ``eq`` means ``expr == 0``.
Variable ``type`` is optional and defaults to ``continuous``; ``lower``/``upper`` may be
``null`` for unbounded.
"""
import math

from chalicelib.expr import ExpressionError, RESERVED_NAMES, names_used, parse

SOLVER_ALIASES = {
    "scipy": "scipy_slsqp",
    "slsqp": "scipy_slsqp",
    "pulp": "pulp_cbc",
    "cbc": "pulp_cbc",
}
KNOWN_SOLVERS = ("scipy_slsqp", "pulp_cbc")
SENSES = {"minimize": "minimize", "min": "minimize", "maximize": "maximize", "max": "maximize"}
VARIABLE_TYPES = ("continuous", "integer", "binary")
CONSTRAINT_TYPES = ("ineq", "eq")
MAX_VARIABLES = 10_000
MAX_CONSTRAINTS = 10_000


class PayloadError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_numeric_array(v, depth=0):
    if _is_number(v):
        return True
    if isinstance(v, list) and depth < 2 and v:
        return all(_is_numeric_array(item, depth + 1) for item in v)
    return False


def _bound(value, label, errors):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in ("inf", "+inf", "-inf"):
        return None
    if not _is_number(value):
        errors.append(f"{label} must be a number or null")
        return None
    return float(value)


def validate_payload(payload):
    """Return a normalized copy of ``payload`` or raise ``PayloadError`` listing every problem found."""
    errors = []
    if not isinstance(payload, dict):
        raise PayloadError(["payload must be a JSON object"])

    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise PayloadError(["meta is required and must be an object"])
    solver = str(meta.get("solver", "")).strip().lower()
    solver = SOLVER_ALIASES.get(solver, solver)
    if not solver:
        errors.append("meta.solver is required")
    elif solver not in KNOWN_SOLVERS:
        errors.append(f"unknown solver {meta.get('solver')!r} (available: {', '.join(KNOWN_SOLVERS)})")
    sense = SENSES.get(str(meta.get("sense", "minimize")).strip().lower())
    if sense is None:
        errors.append("meta.sense must be 'minimize' or 'maximize'")

    # --- variables -------------------------------------------------------
    raw_vars = payload.get("variables")
    variables = []
    if not isinstance(raw_vars, list) or not raw_vars:
        errors.append("variables must be a non-empty list")
        raw_vars = []
    elif len(raw_vars) > MAX_VARIABLES:
        errors.append(f"at most {MAX_VARIABLES} variables are supported")
        raw_vars = []
    seen = set()
    for i, v in enumerate(raw_vars):
        if not isinstance(v, dict):
            errors.append(f"variables[{i}] must be an object")
            continue
        name = v.get("name", f"x{i}")
        if not isinstance(name, str) or not name.isidentifier():
            errors.append(f"variables[{i}].name must be a valid identifier")
            continue
        if name in seen:
            errors.append(f"duplicate variable name {name!r}")
        seen.add(name)
        vtype = str(v.get("type", "continuous")).lower()
        if vtype not in VARIABLE_TYPES:
            errors.append(f"variables[{i}].type must be one of {', '.join(VARIABLE_TYPES)}")
        lower = _bound(v.get("lower"), f"variables[{i}].lower", errors)
        upper = _bound(v.get("upper"), f"variables[{i}].upper", errors)
        if vtype == "binary":
            lower = 0.0 if lower is None else max(lower, 0.0)
            upper = 1.0 if upper is None else min(upper, 1.0)
        if lower is not None and upper is not None and lower > upper:
            errors.append(f"variables[{i}] has lower > upper")
        variables.append({"name": name, "lower": lower, "upper": upper, "type": vtype})

    # --- parameters ------------------------------------------------------
    raw_params = payload.get("parameters", {})
    params = {}
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        errors.append("parameters must be an object mapping names to numbers or lists of numbers")
        raw_params = {}
    for key, value in raw_params.items():
        if not isinstance(key, str) or not key.isidentifier():
            errors.append(f"parameter name {key!r} must be a valid identifier")
        elif key in RESERVED_NAMES:
            errors.append(f"parameter name {key!r} is reserved")
        elif key in seen:
            errors.append(f"parameter {key!r} has the same name as a variable")
        elif not _is_numeric_array(value):
            errors.append(f"parameter {key!r} must be a number, a list of numbers, or a list of lists")
        else:
            params[key] = value
    for name in seen & RESERVED_NAMES:
        errors.append(f"variable name {name!r} is reserved")

    known_names = set(params) | seen | RESERVED_NAMES

    def check_expr(expr, label):
        if not isinstance(expr, str):
            errors.append(f"{label} must be a string")
            return None
        try:
            unknown = names_used(expr) - known_names
        except ExpressionError as e:
            errors.append(f"{label}: {e}")
            return None
        if unknown:
            errors.append(f"{label} references unknown name(s): {', '.join(sorted(unknown))}")
        return expr

    # --- objective -------------------------------------------------------
    objective = payload.get("objective")
    if isinstance(objective, str):  # be lenient: allow a bare string
        objective = {"expr": objective}
    if not isinstance(objective, dict) or "expr" not in objective:
        errors.append("objective must be an object with an 'expr' string")
        objective_expr = None
    else:
        objective_expr = check_expr(objective["expr"], "objective.expr")

    # --- constraints -----------------------------------------------------
    raw_cons = payload.get("constraints", [])
    if raw_cons is None:
        raw_cons = []
    constraints = []
    if not isinstance(raw_cons, list):
        errors.append("constraints must be a list")
        raw_cons = []
    elif len(raw_cons) > MAX_CONSTRAINTS:
        errors.append(f"at most {MAX_CONSTRAINTS} constraints are supported")
        raw_cons = []
    for i, c in enumerate(raw_cons):
        if not isinstance(c, dict):
            errors.append(f"constraints[{i}] must be an object")
            continue
        ctype = str(c.get("type", "")).lower()
        if ctype not in CONSTRAINT_TYPES:
            errors.append(f"constraints[{i}].type must be 'ineq' (expr >= 0) or 'eq' (expr == 0)")
        expr = check_expr(c.get("expr"), f"constraints[{i}].expr")
        constraints.append({"type": ctype, "expr": expr, "name": c.get("name")})

    # --- initial guess / options ----------------------------------------
    initial_guess = payload.get("initial_guess")
    if initial_guess is not None:
        if not isinstance(initial_guess, list) or not all(_is_number(g) for g in initial_guess):
            errors.append("initial_guess must be a list of numbers")
        elif variables and len(initial_guess) != len(variables):
            errors.append(f"initial_guess has {len(initial_guess)} values but there are {len(variables)} variables")
    options = payload.get("options") or {}
    if not isinstance(options, dict):
        errors.append("options must be an object")
        options = {}

    if solver == "scipy_slsqp" and any(v["type"] != "continuous" for v in variables):
        errors.append("scipy_slsqp only handles continuous variables; use solver 'pulp_cbc' for integer/binary variables")

    if errors:
        raise PayloadError(errors)

    return {
        "meta": {**meta, "solver": solver, "sense": sense},
        "variables": variables,
        "parameters": params,
        "objective": {"expr": objective_expr},
        "constraints": constraints,
        "initial_guess": initial_guess,
        "options": options,
    }
