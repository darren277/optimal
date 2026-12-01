"""
Task / appointment scheduling with OR-Tools CP-SAT: ``POST /optimize`` with ``"solver": "schedule"``.

    {
      "meta": {"problem_id": "clinic-tue", "solver": "schedule"},
      "objective": "makespan",          # | "weighted_tardiness" | "weighted_completion"
      "horizon": 600,                   # optional: latest time anything may end (integer time units)
      "resources": [{"id": "dr_lee", "capacity": 1, "available": [[0, 240], [300, 600]]},
                    {"id": "dr_kim", "unavailable": [[120, 180]]},
                    {"id": "room", "capacity": 2}, "nurse"],
      "tasks": [{"id": "consult_1", "duration": 30, "release": 0, "due": 90, "deadline": 200, "weight": 2,
                 "requires": [["dr_lee", "dr_kim"], "room"]},     # one of the doctors AND a room
                {"id": "bloods_1", "duration": 15, "requires": ["nurse"], "optional": true, "weight": 1}],
      "precedences": [["bloods_1", "consult_1"], {"before": "a", "after": "b", "min_gap": 10, "max_gap": 60}],
      "options": {"time_limit": 20}
    }

Times are integers in whatever unit you choose (minutes is typical). Each ``requires`` entry is a
resource id, or a list of ids meaning "any one of these"; a task holds all its requirements for its whole
duration (``demand`` sets units per requirement, default 1). Resources have ``capacity`` (default 1)
and either ``available`` windows or ``unavailable`` blocks. ``release`` = earliest start, ``deadline`` =
hard latest end, ``due`` = soft target used by weighted_tardiness. Optional tasks may be left out; the
solver first schedules as much optional weight as possible, then optimizes the objective. If hard
deadlines make the problem infeasible, it re-solves with them soft and reports which tasks miss and by how much.
"""
from chalicelib.cpsat_util import (CpPayloadError, bound_fields, check_options, is_int, label, make_solver,
                                   stats, status_of)

OBJECTIVES = ("makespan", "weighted_tardiness", "weighted_completion")
MAX_TASKS = 5000


def _windows(raw, where, errors):
    if not isinstance(raw, list):
        errors.append(f"{where} must be a list of [start, end] pairs")
        return []
    out = []
    for w in raw:
        if not (isinstance(w, list) and len(w) == 2 and all(is_int(v) for v in w) and 0 <= w[0] <= w[1]):
            errors.append(f"{where}: each window must be [start, end] integers with 0 <= start <= end")
            return []
        out.append((w[0], w[1]))
    return sorted(out)


def validate_schedule_payload(payload):
    errors = []
    meta = payload.get("meta") or {}
    objective = str(payload.get("objective") or meta.get("objective") or "makespan").lower()
    if objective not in OBJECTIVES:
        errors.append(f"objective must be one of {', '.join(OBJECTIVES)}")

    # --- resources ------------------------------------------------------------------------------
    resources = {}
    raw_res = payload.get("resources", [])
    if not isinstance(raw_res, list):
        errors.append("resources must be a list")
        raw_res = []
    for r in raw_res:
        rid = label(r if not isinstance(r, dict) else r.get("id"))
        if rid is None:
            errors.append("each resource needs an id")
            continue
        if rid in resources:
            errors.append(f"duplicate resource {rid!r}")
        info = {"capacity": 1, "available": None, "unavailable": []}
        if isinstance(r, dict):
            cap = r.get("capacity", 1)
            if not is_int(cap) or cap < 1:
                errors.append(f"resource {rid!r}: capacity must be a positive integer")
            else:
                info["capacity"] = cap
            if "available" in r and "unavailable" in r:
                errors.append(f"resource {rid!r}: give either 'available' or 'unavailable', not both")
            elif "available" in r:
                info["available"] = _windows(r["available"], f"resource {rid!r}.available", errors)
            elif "unavailable" in r:
                info["unavailable"] = _windows(r["unavailable"], f"resource {rid!r}.unavailable", errors)
        resources[rid] = info

    # --- tasks ----------------------------------------------------------------------------------
    raw_tasks = payload.get("tasks")
    tasks = {}
    if not isinstance(raw_tasks, list) or not raw_tasks:
        errors.append("tasks must be a non-empty list")
        raw_tasks = []
    if len(raw_tasks) > MAX_TASKS:
        errors.append(f"at most {MAX_TASKS} tasks are supported")
    for i, t in enumerate(raw_tasks):
        if not isinstance(t, dict) or label(t.get("id")) is None:
            errors.append(f"tasks[{i}] must be an object with an 'id'")
            continue
        tid = t["id"]
        if tid in tasks:
            errors.append(f"duplicate task {tid!r}")
        info = {"duration": t.get("duration"), "release": t.get("release", 0), "deadline": t.get("deadline"),
                "due": t.get("due"), "weight": t.get("weight", 1), "optional": bool(t.get("optional", False)),
                "demand": t.get("demand", 1), "requires": []}
        for key, lo in (("duration", 0), ("release", 0), ("weight", 0), ("demand", 1)):
            if not is_int(info[key]) or info[key] < lo:
                errors.append(f"task {tid!r}: {key} must be an integer >= {lo}"
                              + (" (use whole time units, e.g. minutes)" if key == "duration" else ""))
        for key in ("deadline", "due"):
            if info[key] is not None and (not is_int(info[key]) or info[key] < 0):
                errors.append(f"task {tid!r}: {key} must be a non-negative integer")
        if is_int(info["deadline"]) and is_int(info["duration"]) and is_int(info["release"]) \
                and info["release"] + info["duration"] > info["deadline"]:
            errors.append(f"task {tid!r}: release + duration is after its deadline")
        reqs = t.get("requires", [])
        if not isinstance(reqs, list):
            reqs = [reqs]
        for req in reqs:
            options = req if isinstance(req, list) else [req]
            unknown = [o for o in options if o not in resources]
            if not options or unknown:
                errors.append(f"task {tid!r}: unknown resource(s) {unknown or req!r}")
                continue
            too_big = [o for o in options if is_int(info["demand"]) and info["demand"] > resources[o]["capacity"]]
            if len(too_big) == len(options):
                errors.append(f"task {tid!r}: demand {info['demand']} exceeds the capacity of every option {options}")
            info["requires"].append(list(options))
        if objective == "weighted_tardiness" and info["due"] is None:
            info["due"] = info["deadline"]  # a deadline doubles as the due date; None means "never late"
        tasks[tid] = info

    # --- precedences ----------------------------------------------------------------------------
    precedences = []
    for i, p in enumerate(payload.get("precedences", []) or []):
        if isinstance(p, list) and len(p) == 2:
            p = {"before": p[0], "after": p[1]}
        if not isinstance(p, dict) or p.get("before") not in tasks or p.get("after") not in tasks:
            errors.append(f"precedences[{i}] must name two known tasks: [before, after] or {{before, after, min_gap}}")
            continue
        gap, max_gap = p.get("min_gap", 0), p.get("max_gap")
        if not is_int(gap) or (max_gap is not None and (not is_int(max_gap) or max_gap < gap)):
            errors.append(f"precedences[{i}]: min_gap/max_gap must be integers with min_gap <= max_gap")
            continue
        precedences.append((p["before"], p["after"], gap, max_gap))
    # cycles make the model infeasible with an unhelpful message; catch them here
    graph = {t: [] for t in tasks}
    for a, b, _, _ in precedences:
        graph[a].append(b)
    state = {}

    def has_cycle(u):
        state[u] = 1
        for v in graph[u]:
            if state.get(v) == 1 or (state.get(v) is None and has_cycle(v)):
                return True
        state[u] = 2
        return False

    import sys
    sys.setrecursionlimit(max(sys.getrecursionlimit(), len(tasks) + 100))
    if any(state.get(t) is None and has_cycle(t) for t in tasks):
        errors.append("precedences contain a cycle")

    horizon = payload.get("horizon")
    if horizon is not None and (not is_int(horizon) or horizon <= 0):
        errors.append("horizon must be a positive integer")
    options = check_options(payload.get("options") or {}, errors)

    if errors:
        raise CpPayloadError(errors)

    if horizon is None:  # long enough for any sensible schedule
        busy = max([w[1] for r in resources.values() for w in (r["available"] or r["unavailable"])] or [0])
        horizon = max([info["release"] for info in tasks.values()] + [busy]) + sum(i["duration"] for i in tasks.values()) \
            + sum(max(g, 0) for _, _, g, _ in precedences)
        horizon = max(horizon, max([i["deadline"] or 0 for i in tasks.values()] + [1]))
    return {"kind": "schedule", "meta": {**meta, "solver": "schedule"}, "objective": objective, "horizon": horizon,
            "resources": resources, "tasks": tasks, "precedences": precedences, "options": options}


# ------------------------------------------------------------------------------------------------
# model
# ------------------------------------------------------------------------------------------------

def _blocked(info, horizon):
    """Unavailable [start, end) blocks for a resource within the horizon."""
    if info["available"] is None:
        return [(s, min(e, horizon)) for s, e in info["unavailable"] if s < horizon and e > s]
    blocks, t = [], 0
    for s, e in info["available"]:
        if s > t:
            blocks.append((t, s))
        t = max(t, e)
    if t < horizon:
        blocks.append((t, horizon))
    return [(s, e) for s, e in blocks if e > s]


def _build(problem, soft_deadlines=False):
    from ortools.sat.python import cp_model

    m = cp_model.CpModel()
    H, tasks = problem["horizon"], problem["tasks"]
    start, end, present, choice = {}, {}, {}, {}
    usage = {r: [] for r in problem["resources"]}  # resource -> [(interval, demand)]
    pools = {}  # frozenset of alternative resources -> [(task interval, demand)]
    lateness_vars = {}

    for tid, t in tasks.items():
        hard_end = H if (t["deadline"] is None or soft_deadlines) else min(H, t["deadline"])
        s = m.NewIntVar(t["release"], max(t["release"], hard_end - t["duration"]), f"start[{tid}]")
        e = m.NewIntVar(t["release"] + t["duration"], max(t["release"] + t["duration"], hard_end), f"end[{tid}]")
        m.Add(e == s + t["duration"])
        p = m.NewBoolVar(f"present[{tid}]") if t["optional"] else None
        if p is None:
            interval = m.NewIntervalVar(s, t["duration"], e, f"iv[{tid}]")
        else:
            interval = m.NewOptionalIntervalVar(s, t["duration"], e, p, f"iv[{tid}]")
        start[tid], end[tid], present[tid] = s, e, p
        for k, options in enumerate(t["requires"]):
            if len(options) == 1:
                usage[options[0]].append((interval, t["demand"]))
                choice[tid, k] = {options[0]: p if p is not None else 1}
                continue
            pools.setdefault(frozenset(options), []).append((interval, t["demand"]))
            picks = {}
            for r in options:
                if t["demand"] > problem["resources"][r]["capacity"]:
                    continue
                b = m.NewBoolVar(f"use[{tid},{k},{r}]")
                usage[r].append((m.NewOptionalIntervalVar(s, t["duration"], e, b, f"iv[{tid},{r}]"), t["demand"]))
                picks[r] = b
            m.Add(sum(picks.values()) == (p if p is not None else 1))
            choice[tid, k] = picks
        if soft_deadlines and t["deadline"] is not None:
            late = m.NewIntVar(0, H, f"miss[{tid}]")
            if p is None:
                m.Add(late >= e - t["deadline"])
            else:
                m.Add(late >= e - t["deadline"]).OnlyEnforceIf(p)
            lateness_vars[tid] = late

    for r, info in problem["resources"].items():
        blocks = [m.NewIntervalVar(a, b - a, b, f"blocked[{r},{a}]") for a, b in _blocked(info, H)]
        intervals = [iv for iv, _ in usage[r]] + blocks
        if not usage[r]:
            continue
        if info["capacity"] == 1:
            m.AddNoOverlap(intervals)
        else:
            m.AddCumulative(intervals, [d for _, d in usage[r]] + [info["capacity"]] * len(blocks), info["capacity"])

    # Redundant pool constraints: tasks that may use any of a group of resources can't, in total, exceed the
    # group's combined capacity at any moment. Implied by the per-resource constraints, but it gives CP-SAT a
    # far stronger bound on "any one of these doctors" choices (60-appointment instance: bound 2 -> see tests).
    for group, items in pools.items():
        if len(items) > 1:
            cap = sum(problem["resources"][r]["capacity"] for r in group)
            m.AddCumulative([iv for iv, _ in items], [d for _, d in items], cap)

    for a, b, gap, max_gap in problem["precedences"]:
        both = [x for x in (present[a], present[b]) if x is not None]
        c = m.Add(start[b] >= end[a] + gap)
        if both:
            c.OnlyEnforceIf(both)
        if max_gap is not None:
            c2 = m.Add(start[b] <= end[a] + max_gap)
            if both:
                c2.OnlyEnforceIf(both)

    # --- objective --------------------------------------------------------------------------------
    terms = {}
    obj = problem["objective"]
    if obj == "makespan":
        makespan = m.NewIntVar(0, H, "makespan")
        for tid in tasks:
            c = m.Add(makespan >= end[tid])
            if present[tid] is not None:
                c.OnlyEnforceIf(present[tid])
        base, base_ub = makespan, H
        terms["makespan"] = makespan
    elif obj == "weighted_tardiness":
        parts = []
        for tid, t in tasks.items():
            if t["due"] is None or not t["weight"]:
                continue
            tard = m.NewIntVar(0, H, f"tardy[{tid}]")
            c = m.Add(tard >= end[tid] - t["due"])
            if present[tid] is not None:
                c.OnlyEnforceIf(present[tid])
            parts.append(t["weight"] * tard)
            terms.setdefault("tardiness", {})[tid] = tard
        base = sum(parts) if parts else 0
        base_ub = H * sum(t["weight"] for t in tasks.values()) or 1
    else:  # weighted_completion
        parts = []
        for tid, t in tasks.items():
            if present[tid] is None:
                parts.append(t["weight"] * end[tid])
            else:  # absent tasks don't count
                ce = m.NewIntVar(0, H, f"cend[{tid}]")
                m.Add(ce == end[tid]).OnlyEnforceIf(present[tid])
                m.Add(ce == 0).OnlyEnforceIf(present[tid].Not())
                parts.append(t["weight"] * ce)
        base = sum(parts) if parts else 0
        base_ub = H * sum(t["weight"] for t in tasks.values()) or 1

    if soft_deadlines:
        # Diagnosis mode: only the total deadline overrun matters.
        m.Minimize(sum(lateness_vars.values()))
    else:
        # Lexicographic via weights: schedule as much optional weight as possible, then the objective.
        optional_value = [(t["weight"] or 1) * present[tid].Not() for tid, t in tasks.items() if present[tid] is not None]
        m.Minimize((base_ub + 1) * sum(optional_value) + base if optional_value else base)
    return m, {"start": start, "end": end, "present": present, "choice": choice, "terms": terms,
               "base": base, "lateness": lateness_vars}


def _output(problem, solver, v):
    tasks = problem["tasks"]
    rows, by_resource, unscheduled = [], {r: [] for r in problem["resources"]}, []
    for tid, t in tasks.items():
        if v["present"][tid] is not None and not solver.Value(v["present"][tid]):
            unscheduled.append(tid)
            continue
        s, e = solver.Value(v["start"][tid]), solver.Value(v["end"][tid])
        used = []
        for k, _ in enumerate(t["requires"]):
            picks = v["choice"][tid, k]
            for r, b in picks.items():
                if (isinstance(b, int) and b == 1) or (not isinstance(b, int) and solver.Value(b)):
                    used.append(r)
                    by_resource[r].append([s, e, tid])
        row = {"task": tid, "start": s, "end": e, "resources": used}
        if t["due"] is not None:
            row["late_by"] = max(0, e - t["due"])
        if t["deadline"] is not None:
            row["deadline"] = t["deadline"]
        rows.append(row)
    rows.sort(key=lambda r: (r["start"], str(r["task"])))
    for r in by_resource:
        by_resource[r].sort()
    makespan = max((r["end"] for r in rows), default=0)
    tardiness = sum(tasks[r["task"]]["weight"] * r.get("late_by", 0) for r in rows)
    return rows, {str(k): v for k, v in by_resource.items()}, unscheduled, makespan, tardiness


def solve(problem):
    from ortools.sat.python import cp_model

    model, v = _build(problem)
    solver = make_solver(problem["options"])
    code = solver.Solve(model)
    status, success, message = status_of(solver, code)
    result = {"problem_id": problem["meta"].get("problem_id"), "solver": "schedule", "objective": problem["objective"],
              "status": status, "success": success, "message": message, "x": None, "variables": None,
              "horizon": problem["horizon"],
              "problem_class": {"type": "scheduling", "description": "Resource-constrained scheduling (CP-SAT)",
                                "tasks": len(problem["tasks"]), "resources": len(problem["resources"]),
                                "optional_tasks": sum(t["optional"] for t in problem["tasks"].values()),
                                "recommended_solver": "schedule"}}
    if code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        rows, by_resource, unscheduled, makespan, tardiness = _output(problem, solver, v)
        base = v["base"]
        result.update(fun=float(base if isinstance(base, int) else solver.Value(base)), schedule=rows,
                      by_resource=by_resource, unscheduled=unscheduled, makespan=makespan,
                      weighted_tardiness=tardiness, solver_stats=stats(solver))
        if not any(t["optional"] for t in problem["tasks"].values()):  # bound is on the combined objective otherwise
            result.update(bound_fields(solver, code))
        return result

    result["fun"] = None
    if code == cp_model.INFEASIBLE and any(t["deadline"] is not None for t in problem["tasks"].values()):
        model2, v2 = _build(problem, soft_deadlines=True)
        solver2 = make_solver(problem["options"])
        if solver2.Solve(model2) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            rows, by_resource, unscheduled, makespan, _ = _output(problem, solver2, v2)
            missed = [{"task": tid, "deadline": problem["tasks"][tid]["deadline"],
                       "end": solver2.Value(v2["end"][tid]), "late_by": solver2.Value(late)}
                      for tid, late in v2["lateness"].items() if solver2.Value(late)]
            result.update(message="Not every deadline can be met; the closest schedule (minimum total overrun "
                                  "past deadlines) is attached and `missed_deadlines` lists the overruns",
                          missed_deadlines=missed, closest_schedule=rows, closest_by_resource=by_resource)
        else:
            result["message"] += "; it stays infeasible even without deadlines (check resources and precedences)"
    result["solver_stats"] = stats(solver)
    return result
