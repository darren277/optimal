"""
Payload validation for ``POST /optimize``.

Pure Python on purpose (no NumPy/pydantic), so the API Lambda can reject bad
payloads with a 400 before paying for a solver Lambda invocation.

The original flat payload (what ``amt_nano.services.optimal.OptimalSchema`` sends) is
still valid as-is::

    {
      "meta": {"problem_id": "...", "solver": "scipy_slsqp" | "pulp_cbc" | "scip", "sense": "minimize" | "maximize"},
      "variables": [{"name": "x0", "lower": 0, "upper": 10, "type": "continuous"}, ...],
      "parameters": {"cost": [1.0, 2.0], "A": [[1, 2], [3, 4]], "budget": 100},
      "objective": {"expr": "dot(cost, x)"},
      "constraints": [{"type": "ineq", "expr": "budget - dot(cost, x)"}, ...],
      "initial_guess": [1.0, 1.0],          # optional, SciPy only
      "options": {"maxiter": 500}           # optional, solver-specific
    }

Indexed modelling (optional)::

    "sets": {"nurses": ["ann", "bob"], "shifts": ["am", "pm", "night"], "days": 7},
    "variables": [{"name": "assign", "index": ["nurses", "shifts"], "type": "binary"}],
    "parameters": {"cost": {"ann": 50, "bob": 42},                      # keyed by set labels
                   "demand": {"index": ["shifts"], "values": [2, 2, 1]},
                   "avail": {"index": ["nurses", "shifts"], "values": {"ann": {"night": 0}}, "default": 1}},
    "objective": {"expr": "sum(cost[n] * assign[n, s] for n in nurses for s in shifts)"},
    "constraints": [{"type": "ineq", "expr": "sum(assign[n, s] for n in nurses) - demand[s]",
                     "forall": {"s": "shifts"}, "name": "coverage"},
                    {"type": "ineq", "expr": "avail[n, s] - assign[n, s]",
                     "forall": {"n": "nurses", "s": "shifts"}, "where": "avail[n, s] < 1"}]

Constraint convention (same as SciPy): ``ineq`` means ``expr >= 0``; ``eq`` means ``expr == 0``.
Variable ``type`` defaults to ``continuous``; ``lower``/``upper`` may be ``null`` for unbounded.

The normalized problem adds a flat layout every solver uses::

    "variables": [{"name", "index", "shape", "size", "offset", "lower", "upper", "type"}],
    "flat": {"lower": [...], "upper": [...], "type": [...], "labels": ["assign[ann,am]", ...]},
    "n": total number of scalar variables
"""
import itertools
import math
import re

from chalicelib.expr import ExpressionError, RESERVED_NAMES, comprehension_sets, names_used

SOLVER_ALIASES = {
    "scipy": "scipy_slsqp",
    "slsqp": "scipy_slsqp",
    "pulp": "pulp_cbc",
    "cbc": "pulp_cbc",
    "pyscipopt": "scip",
    "scip_minlp": "scip",
    "trust-constr": "scipy_trust_constr",
    "trust_constr": "scipy_trust_constr",
    "scipy_trust-constr": "scipy_trust_constr",
    "lbfgsb": "scipy_lbfgsb",
    "l-bfgs-b": "scipy_lbfgsb",
    "scipy_l-bfgs-b": "scipy_lbfgsb",
}
KNOWN_SOLVERS = ("scipy_slsqp", "scipy_trust_constr", "scipy_lbfgsb", "pulp_cbc", "scip", "graph", "roster",
                 "schedule")
# OR-Tools CP-SAT problem types (own payloads, own Lambda)
CPSAT_SOLVER_ALIASES = {"roster": "roster", "rostering": "roster", "staff_roster": "roster", "nurse_roster": "roster",
                        "schedule": "schedule", "scheduling": "schedule", "appointments": "schedule",
                        "job_shop": "schedule"}
# meta.solver values that mean "graph": (problem, algorithm) they imply; None = take it from meta
GRAPH_SOLVER_ALIASES = {
    "graph": (None, None), "shortest_path": ("shortest_path", None),
    "dijkstra": ("shortest_path", "dijkstra"), "djikstra": ("shortest_path", "dijkstra"),
    "bellman_ford": ("shortest_path", "bellman_ford"), "astar": ("shortest_path", "astar"),
    "a*": ("shortest_path", "astar"), "bfs": ("shortest_path", "bfs"),
    "mst": ("mst", None), "minimum_spanning_tree": ("mst", None), "spanning_tree": ("mst", None),
    "max_flow": ("max_flow", None), "maxflow": ("max_flow", None), "min_cut": ("max_flow", None),
    "assignment": ("assignment", None), "matching": ("assignment", None),
}
SENSES = {"minimize": "minimize", "min": "minimize", "maximize": "maximize", "max": "maximize"}
VARIABLE_TYPES = ("continuous", "integer", "binary")
CONSTRAINT_TYPES = ("ineq", "eq")
MAX_VARIABLES = 20_000
MAX_CONSTRAINTS = 10_000
MAX_SET_SIZE = 10_000
MAX_PARAMETER_ELEMENTS = 1_000_000

_FORALL_TEXT = re.compile(r"^\s*([A-Za-z_]\w*)\s+in\s+([A-Za-z_]\w*)\s*$")


class PayloadError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_numeric_array(v, depth=0):
    if _is_number(v):
        return True
    if isinstance(v, list) and depth < 4 and v:
        return all(_is_numeric_array(item, depth + 1) for item in v)
    return False


def _shape_of(v):
    shape = []
    while isinstance(v, list):
        shape.append(len(v))
        v = v[0] if v else None
    return tuple(shape)


def _is_rectangular(v, shape):
    if not shape:
        return _is_number(v)
    return isinstance(v, list) and len(v) == shape[0] and all(_is_rectangular(item, shape[1:]) for item in v)


def _bound(value, label, errors):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in ("inf", "+inf", "-inf"):
        return None
    if not _is_number(value):
        errors.append(f"{label} must be a number or null")
        return None
    return float(value)


def _as_index_list(raw):
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and all(isinstance(s, str) for s in raw):
        return list(raw)
    return None


def _label_key(label):
    return str(label)


# ---------------------------------------------------------------------------------------------
# sets
# ---------------------------------------------------------------------------------------------

def _normalize_sets(raw, errors):
    sets = {}
    if raw is None:
        return sets
    if not isinstance(raw, dict):
        errors.append("sets must be an object mapping set names to a list of labels or a size")
        return sets
    for name, value in raw.items():
        if not isinstance(name, str) or not name.isidentifier():
            errors.append(f"set name {name!r} must be a valid identifier")
            continue
        if name in RESERVED_NAMES:
            errors.append(f"set name {name!r} is reserved")
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            labels = list(range(value)) if value > 0 else None
        elif isinstance(value, list) and value and all(
            isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool)) for v in value
        ):
            labels = list(value)
        else:
            labels = None
        if labels is None:
            errors.append(f"set {name!r} must be a positive integer size or a non-empty list of string/integer labels")
            continue
        if len(labels) > MAX_SET_SIZE:
            errors.append(f"set {name!r} has more than {MAX_SET_SIZE} elements")
            continue
        if len({_label_key(v) for v in labels}) != len(labels):
            errors.append(f"set {name!r} has duplicate labels")
            continue
        sets[name] = labels
    return sets


# ---------------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------------

def _infer_dict_index(value, sets):
    """For a label-keyed dict (possibly nested), find the unique set at each level whose labels cover the keys."""
    index = []
    level = [value]
    while level and all(isinstance(v, dict) for v in level):
        keys = set()
        for d in level:
            keys.update(_label_key(k) for k in d)
        matches = [name for name, labels in sets.items() if keys <= {_label_key(l) for l in labels}]
        if len(matches) != 1:
            return None, (
                f"keys {sorted(keys)[:5]} match {'no' if not matches else 'several'} set(s)"
                + (f" ({', '.join(matches)})" if matches else "")
                + "; give an explicit {\"index\": [...], \"values\": ...}"
            )
        index.append(matches[0])
        level = [v for d in level for v in d.values()]
    return index, None


def _dense_from_dict(values, index, sets, default, label):
    """Turn a (nested) label-keyed dict into a dense nested list in set order."""
    errors = []

    def build(node, depth):
        labels = sets[index[depth]]
        known = {_label_key(l) for l in labels}
        if not isinstance(node, dict):
            errors.append(f"{label}: expected an object keyed by labels of set {index[depth]!r}")
            return None
        extra = [k for k in node if _label_key(k) not in known]
        if extra:
            errors.append(f"{label}: unknown label(s) {extra[:5]} for set {index[depth]!r}")
        by_key = {_label_key(k): v for k, v in node.items()}
        out = []
        for l in labels:
            item = by_key.get(_label_key(l))
            if item is None:
                if default is None:
                    errors.append(f"{label}: missing value for {index[depth]}={l!r} (or give a 'default')")
                    out.append(0.0)
                elif depth + 1 < len(index):
                    out.append(build({}, depth + 1))
                else:
                    out.append(float(default))
            elif depth + 1 < len(index):
                out.append(build(item, depth + 1))
            elif _is_number(item):
                out.append(float(item))
            else:
                errors.append(f"{label}: value for {index[depth]}={l!r} must be a number")
                out.append(0.0)
        return out

    return build(values, 0), errors


def _normalize_parameter(key, value, sets, errors):
    label = f"parameter {key!r}"
    if _is_numeric_array(value):
        if isinstance(value, list) and not _is_rectangular(value, _shape_of(value)):
            errors.append(f"{label} must be rectangular (all rows the same length)")
            return None
        return value

    if isinstance(value, dict) and ("values" in value or "index" in value):
        index = _as_index_list(value.get("index"))
        if index is None:
            errors.append(f"{label}.index must be a set name or a list of set names")
            return None
        missing = [s for s in index if s not in sets]
        if missing:
            errors.append(f"{label}.index references unknown set(s): {', '.join(missing)}")
            return None
        values, default = value.get("values"), value.get("default")
        if default is not None and not _is_number(default):
            errors.append(f"{label}.default must be a number")
            return None
        shape = tuple(len(sets[s]) for s in index)
        if isinstance(values, dict):
            if not index:
                inferred, problem = _infer_dict_index(values, sets)
                if problem:
                    errors.append(f"{label}: {problem}")
                    return None
                index = inferred
            dense, problems = _dense_from_dict(values, index, sets, default, label)
            errors.extend(problems)
            return dense
        if values is None and default is not None and index:
            def filled(depth):
                return [filled(depth + 1) if depth + 1 < len(shape) else float(default) for _ in range(shape[depth])]
            return filled(0)
        if not _is_numeric_array(values) or not _is_rectangular(values, shape):
            errors.append(f"{label}.values must be a nested list of shape {list(shape)} (sets {index}) "
                          f"or an object keyed by labels")
            return None
        return values

    if isinstance(value, dict):  # bare label-keyed dict: infer which set(s) it is indexed by
        index, problem = _infer_dict_index(value, sets)
        if problem:
            errors.append(f"{label}: {problem}")
            return None
        dense, problems = _dense_from_dict(value, index, sets, None, label)
        errors.extend(problems)
        return dense

    errors.append(f"{label} must be a number, a (nested) list of numbers, or an object keyed by set labels")
    return None


def _count(value):
    if isinstance(value, list):
        return sum(_count(v) for v in value)
    return 1


# ---------------------------------------------------------------------------------------------
# constraints
# ---------------------------------------------------------------------------------------------

def _normalize_forall(raw, label, errors):
    """Accept {"s": "shifts"}, ["s in shifts", ...], "s in shifts" or [["s", "shifts"], ...]."""
    if raw is None:
        return []
    pairs = []
    if isinstance(raw, dict):
        pairs = list(raw.items())
    else:
        items = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else None
        if items is None:
            errors.append(f"{label}.forall must be an object like {{\"s\": \"shifts\"}}")
            return []
        for item in items:
            if isinstance(item, str) and _FORALL_TEXT.match(item):
                pairs.append(_FORALL_TEXT.match(item).groups())
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append(tuple(item))
            else:
                errors.append(f"{label}.forall entries must look like \"s in shifts\"")
                return []
    out = []
    for var, set_name in pairs:
        if not isinstance(var, str) or not var.isidentifier() or not isinstance(set_name, str):
            errors.append(f"{label}.forall must map loop variable names to set names")
            return []
        out.append((var, set_name))
    return out


# ---------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------

def validate_payload(payload):
    """Return a normalized copy of ``payload`` or raise ``PayloadError`` listing every problem found."""
    errors = []
    if not isinstance(payload, dict):
        raise PayloadError(["payload must be a JSON object"])

    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise PayloadError(["meta is required and must be an object"])
    solver = str(meta.get("solver", "")).strip().lower()
    cp_kind = CPSAT_SOLVER_ALIASES.get(solver)
    if solver == "cpsat":
        cp_kind = CPSAT_SOLVER_ALIASES.get(str(meta.get("problem", "")).strip().lower())
        if cp_kind is None:
            raise PayloadError(["solver 'cpsat' needs meta.problem: 'roster' or 'schedule'"])
    if cp_kind is not None:
        from chalicelib.cpsat_util import CpPayloadError
        try:
            if cp_kind == "roster":
                from chalicelib.roster import validate_roster_payload
                return validate_roster_payload(payload)
            from chalicelib.schedule import validate_schedule_payload
            return validate_schedule_payload(payload)
        except CpPayloadError as e:
            raise PayloadError(e.errors) from None
    if solver in GRAPH_SOLVER_ALIASES:
        from chalicelib.graph import GraphPayloadError, validate_graph_payload
        try:
            problem_kind, algorithm = GRAPH_SOLVER_ALIASES[solver]
            return validate_graph_payload(payload, algorithm=algorithm, problem=problem_kind)
        except GraphPayloadError as e:
            raise PayloadError(e.errors) from None
    solver = SOLVER_ALIASES.get(solver, solver)
    if not solver:
        errors.append("meta.solver is required")
    elif solver not in KNOWN_SOLVERS:
        errors.append(f"unknown solver {meta.get('solver')!r} (available: {', '.join(KNOWN_SOLVERS)})")
    sense = SENSES.get(str(meta.get("sense", "minimize")).strip().lower())
    if sense is None:
        errors.append("meta.sense must be 'minimize' or 'maximize'")

    sets = _normalize_sets(payload.get("sets"), errors)

    # --- variables -------------------------------------------------------
    raw_vars = payload.get("variables")
    blocks = []
    if not isinstance(raw_vars, list) or not raw_vars:
        errors.append("variables must be a non-empty list")
        raw_vars = []
    seen = set()
    offset = 0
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
        if name in sets:
            errors.append(f"variable {name!r} has the same name as a set")
        seen.add(name)
        index = _as_index_list(v.get("index", v.get("indices")))
        if index is None:
            errors.append(f"variables[{i}].index must be a set name or a list of set names")
            index = []
        missing = [s for s in index if s not in sets]
        if missing:
            errors.append(f"variables[{i}] ({name}) is indexed by unknown set(s): {', '.join(missing)}")
            index = []
        shape = tuple(len(sets[s]) for s in index)
        size = math.prod(shape) if shape else 1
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
        blocks.append({"name": name, "index": index, "shape": list(shape), "size": size, "offset": offset,
                       "lower": lower, "upper": upper, "type": vtype})
        offset += size
    n_total = offset
    if n_total > MAX_VARIABLES:
        errors.append(f"problem has {n_total} scalar variables; at most {MAX_VARIABLES} are supported")

    # --- parameters ------------------------------------------------------
    raw_params = payload.get("parameters", {})
    params = {}
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        errors.append("parameters must be an object mapping names to values")
        raw_params = {}
    n_elements = 0
    for key, value in raw_params.items():
        if not isinstance(key, str) or not key.isidentifier():
            errors.append(f"parameter name {key!r} must be a valid identifier")
        elif key in RESERVED_NAMES:
            errors.append(f"parameter name {key!r} is reserved")
        elif key in seen:
            errors.append(f"parameter {key!r} has the same name as a variable")
        elif key in sets:
            errors.append(f"parameter {key!r} has the same name as a set")
        else:
            normalized = _normalize_parameter(key, value, sets, errors)
            if normalized is not None:
                params[key] = normalized
                n_elements += _count(normalized)
    if n_elements > MAX_PARAMETER_ELEMENTS:
        errors.append(f"parameters hold more than {MAX_PARAMETER_ELEMENTS} numbers")
    for name in seen & RESERVED_NAMES:
        errors.append(f"variable name {name!r} is reserved")

    known_names = set(params) | seen | set(sets) | RESERVED_NAMES

    def check_expr(expr, label, extra_names=()):
        if not isinstance(expr, str):
            errors.append(f"{label} must be a string")
            return None
        try:
            unknown = names_used(expr) - known_names - set(extra_names)
            not_sets = comprehension_sets(expr) - set(sets)
        except ExpressionError as e:
            errors.append(f"{label}: {e}")
            return None
        if unknown:
            errors.append(f"{label} references unknown name(s): {', '.join(sorted(unknown))}")
        if not_sets - unknown:
            errors.append(f"{label} iterates over {', '.join(sorted(not_sets - unknown))}, which is not a set")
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
        errors.append(f"at most {MAX_CONSTRAINTS} constraint entries are supported")
        raw_cons = []
    for i, c in enumerate(raw_cons):
        label = f"constraints[{i}]"
        if not isinstance(c, dict):
            errors.append(f"{label} must be an object")
            continue
        ctype = str(c.get("type", "")).lower()
        if ctype not in CONSTRAINT_TYPES:
            errors.append(f"{label}.type must be 'ineq' (expr >= 0) or 'eq' (expr == 0)")
        forall = _normalize_forall(c.get("forall"), label, errors)
        loop_vars = [var for var, _ in forall]
        for var, set_name in forall:
            if set_name not in sets:
                errors.append(f"{label}.forall uses unknown set {set_name!r}")
            if var in known_names:
                errors.append(f"{label}.forall loop variable {var!r} clashes with an existing name")
        if len(set(loop_vars)) != len(loop_vars):
            errors.append(f"{label}.forall repeats a loop variable")
        expr = check_expr(c.get("expr"), f"{label}.expr", loop_vars)
        where = c.get("where")
        if where is not None:
            where = check_expr(where, f"{label}.where", loop_vars)
            if where is not None and not forall:
                errors.append(f"{label}.where only makes sense together with forall")
        constraints.append({"type": ctype, "expr": expr, "name": c.get("name"), "forall": forall, "where": where})

    # --- initial guess / options ----------------------------------------
    initial_guess = payload.get("initial_guess")
    if initial_guess is not None:
        if not isinstance(initial_guess, list) or not all(_is_number(g) for g in initial_guess):
            errors.append("initial_guess must be a flat list of numbers (one per scalar variable)")
        elif blocks and len(initial_guess) != n_total:
            errors.append(f"initial_guess has {len(initial_guess)} values but there are {n_total} scalar variables")
    options = payload.get("options") or {}
    if not isinstance(options, dict):
        errors.append("options must be an object")
        options = {}

    if solver.startswith("scipy_") and any(b["type"] != "continuous" for b in blocks):
        errors.append(f"{solver} only handles continuous variables; use solver 'pulp_cbc' (linear) or "
                      "'scip' (nonlinear) for integer/binary variables")
    if solver == "scipy_lbfgsb" and constraints:
        errors.append("scipy_lbfgsb handles variable bounds only; move constraints into bounds or use "
                      "'scipy_slsqp' / 'scipy_trust_constr'")
    if "multi_start" in options:
        ms = options["multi_start"]
        if not isinstance(ms, int) or isinstance(ms, bool) or not 1 <= ms <= 100:
            errors.append("options.multi_start must be an integer from 1 to 100")
        elif not solver.startswith("scipy_"):
            errors.append("options.multi_start applies to the scipy_* solvers (pulp_cbc and scip are already global)")

    if errors:
        raise PayloadError(errors)

    flat = {"lower": [], "upper": [], "type": [], "labels": []}
    for b in blocks:
        flat["lower"].extend([b["lower"]] * b["size"])
        flat["upper"].extend([b["upper"]] * b["size"])
        flat["type"].extend([b["type"]] * b["size"])
        if b["index"]:
            for combo in itertools.product(*[sets[s] for s in b["index"]]):
                flat["labels"].append(f"{b['name']}[{','.join(_label_key(c) for c in combo)}]")
        else:
            flat["labels"].append(b["name"])

    return {
        "meta": {**meta, "solver": solver, "sense": sense},
        "sets": sets,
        "variables": blocks,
        "flat": flat,
        "n": n_total,
        "parameters": params,
        "objective": {"expr": objective_expr},
        "constraints": constraints,
        "initial_guess": initial_guess,
        "options": options,
    }
