"""Scheduling (CP-SAT): optimality against brute force, and every hard rule on a clinic day."""
import copy
import itertools
import random

import pytest

pytest.importorskip("ortools")

from chalicelib.schema import PayloadError  # noqa: E402
from chalicelib.solvers import solve  # noqa: E402

CLINIC = {
    "meta": {"problem_id": "clinic-tue", "solver": "schedule"}, "objective": "weighted_tardiness",
    "resources": [{"id": "dr_lee", "available": [[0, 180], [240, 480]]}, {"id": "dr_kim", "unavailable": [[60, 120]]},
                  {"id": "room", "capacity": 2}, "nurse"],
    "tasks": [
        {"id": "bloods_a", "duration": 15, "requires": ["nurse"]},
        {"id": "consult_a", "duration": 30, "due": 60, "weight": 3, "requires": [["dr_lee", "dr_kim"], "room"]},
        {"id": "consult_b", "duration": 45, "due": 90, "weight": 1, "requires": [["dr_lee", "dr_kim"], "room"]},
        {"id": "consult_c", "duration": 30, "due": 60, "weight": 2, "requires": ["dr_kim", "room"]},
        {"id": "consult_d", "duration": 40, "due": 120, "weight": 2, "requires": [["dr_lee", "dr_kim"], "room"]},
        {"id": "procedure", "duration": 90, "release": 60, "deadline": 300, "requires": ["dr_lee", "nurse", "room"]},
        {"id": "followup", "duration": 20, "requires": [["dr_lee", "dr_kim"]], "optional": True, "weight": 1}],
    "precedences": [["bloods_a", "consult_a"], {"before": "consult_a", "after": "procedure", "min_gap": 15}],
}


def check_schedule(payload, r):
    """Independent check of every hard rule in a schedule result."""
    res = {x if isinstance(x, str) else x["id"]: x for x in payload["resources"]}
    tasks = {t["id"]: t for t in payload["tasks"]}
    rows = {row["task"]: row for row in r["schedule"]}
    for tid, t in tasks.items():
        if t.get("optional") and tid not in rows:
            continue
        row = rows[tid]
        assert row["end"] - row["start"] == t["duration"]
        assert row["start"] >= t.get("release", 0)
        if "deadline" in t:
            assert row["end"] <= t["deadline"]
        assert len(row["resources"]) == len(t.get("requires", []))
        for req, used in zip(t.get("requires", []), row["resources"]):
            assert used in (req if isinstance(req, list) else [req])
    for rid, spec in res.items():
        cap = spec.get("capacity", 1) if isinstance(spec, dict) else 1
        busy = [(row["start"], row["end"]) for row in rows.values() if rid in row["resources"]]
        for t in range(0, max([e for _, e in busy] + [0])):
            assert sum(s <= t < e for s, e in busy) <= cap, (rid, t)
        if isinstance(spec, dict) and "available" in spec:
            for s, e in busy:
                assert any(a <= s and e <= b for a, b in spec["available"]), (rid, s, e)
        if isinstance(spec, dict) and "unavailable" in spec:
            for s, e in busy:
                assert all(e <= a or s >= b for a, b in spec["unavailable"]), (rid, s, e)
    for p in payload.get("precedences", []):
        a, b, gap = (p[0], p[1], 0) if isinstance(p, list) else (p["before"], p["after"], p.get("min_gap", 0))
        if a in rows and b in rows:
            assert rows[b]["start"] >= rows[a]["end"] + gap


def test_clinic_day_respects_every_rule():
    r = solve(copy.deepcopy(CLINIC))
    assert r["status"] == "optimal" and r["fun"] == r["weighted_tardiness"]
    check_schedule(CLINIC, r)


@pytest.mark.parametrize("seed", range(10))
def test_single_machine_weighted_tardiness_matches_brute_force(seed):
    rng = random.Random(seed)
    tasks = [{"id": f"t{i}", "duration": rng.randint(1, 9), "release": rng.choice([0, 0, rng.randint(0, 15)]),
              "due": rng.randint(5, 30), "weight": rng.randint(1, 4), "requires": ["m"]} for i in range(6)]
    best = None
    for order in itertools.permutations(tasks):  # semi-active schedules dominate for regular objectives
        t = cost = 0
        for job in order:
            t = max(t, job["release"]) + job["duration"]
            cost += job["weight"] * max(0, t - job["due"])
        best = cost if best is None else min(best, cost)
    r = solve({"meta": {"solver": "schedule"}, "objective": "weighted_tardiness", "resources": ["m"], "tasks": tasks})
    assert r["status"] == "optimal" and r["fun"] == best


@pytest.mark.parametrize("seed", range(6))
def test_parallel_machines_makespan_via_alternatives_matches_brute_force(seed):
    rng = random.Random(seed)
    durations = [rng.randint(2, 20) for _ in range(7)]
    best = min(max(sum(d for d, m in zip(durations, assign) if m == k) for k in range(3))
               for assign in itertools.product(range(3), repeat=7))
    tasks = [{"id": f"j{i}", "duration": d, "requires": [["m0", "m1", "m2"]]} for i, d in enumerate(durations)]
    r = solve({"meta": {"solver": "schedule"}, "resources": ["m0", "m1", "m2"], "tasks": tasks})
    assert r["status"] == "optimal" and r["makespan"] == best == r["fun"]


def test_weighted_completion_spt_rule():
    # one machine, weights 1: shortest processing time first is optimal
    durs = [7, 2, 5, 1, 4]
    tasks = [{"id": f"t{i}", "duration": d, "requires": ["m"]} for i, d in enumerate(durs)]
    r = solve({"meta": {"solver": "schedule"}, "objective": "weighted_completion", "resources": ["m"], "tasks": tasks})
    t, expect = 0, 0
    for d in sorted(durs):
        t += d
        expect += t
    assert r["fun"] == expect


def test_optional_tasks_fill_remaining_capacity_by_weight():
    p = {"meta": {"solver": "schedule"}, "horizon": 60, "resources": ["m"],
         "tasks": [{"id": "must", "duration": 40, "requires": ["m"]},
                   {"id": "big", "duration": 30, "optional": True, "weight": 5, "requires": ["m"]},
                   {"id": "small_a", "duration": 10, "optional": True, "weight": 2, "requires": ["m"]},
                   {"id": "small_b", "duration": 10, "optional": True, "weight": 2, "requires": ["m"]}]}
    r = solve(p)
    assert sorted(r["unscheduled"]) == ["big"] and r["makespan"] == 60  # 40 + 10 + 10 fits; 30 doesn't


def test_cumulative_capacity_and_precedence_gaps():
    p = {"meta": {"solver": "schedule"}, "resources": [{"id": "beds", "capacity": 2}],
         "tasks": [{"id": f"p{i}", "duration": 10, "requires": ["beds"]} for i in range(5)],
         "precedences": [{"before": "p0", "after": "p4", "min_gap": 5, "max_gap": 5}]}
    r = solve(p)
    check_schedule(p, r)
    rows = {row["task"]: row for row in r["schedule"]}
    assert rows["p4"]["start"] == rows["p0"]["end"] + 5 and r["makespan"] == 30


def test_missed_deadlines_are_diagnosed():
    p = copy.deepcopy(CLINIC)
    p["tasks"][5]["deadline"] = 120  # procedure: earliest possible end is 150 (via its predecessors)
    p["tasks"][5]["release"] = 0     # so only the precedence chain makes it infeasible, not validation
    r = solve(p)
    assert r["status"] == "infeasible"
    assert r["missed_deadlines"] == [{"task": "procedure", "deadline": 120, "end": 150, "late_by": 30}]


@pytest.mark.parametrize("change, fragment", [
    (lambda p: p["tasks"][0].update(requires=["xray"]), "unknown resource"),
    (lambda p: p["tasks"][0].update(duration=7.5), "whole time units"),
    (lambda p: p["precedences"].append(["procedure", "bloods_a"]), "cycle"),
    (lambda p: p["resources"][0].update(unavailable=[[0, 5]]), "either 'available' or 'unavailable'"),
    (lambda p: p["tasks"][1].update(release=50, deadline=60), "after its deadline"),
    (lambda p: p.update(objective="profit"), "objective must be one of"),
    (lambda p: p["tasks"][0].update(demand=2), "exceeds the capacity"),
])
def test_schedule_validation(change, fragment):
    p = copy.deepcopy(CLINIC)
    change(p)
    with pytest.raises(PayloadError) as e:
        solve(p)
    assert fragment in " | ".join(e.value.errors)


def test_cpsat_solver_name_with_problem_and_routing():
    r = solve({"meta": {"solver": "cpsat", "problem": "schedule"}, "resources": ["m"],
               "tasks": [{"id": "a", "duration": 3, "requires": ["m"]}]})
    assert r["solver"] == "schedule" and r["makespan"] == 3
    with pytest.raises(PayloadError, match="meta.problem"):
        solve({"meta": {"solver": "cpsat"}})
    import app as app_module
    assert app_module.solver_function_name("roster") == app_module.OPTIMIZE_CPSAT_FUNCTION_NAME
    assert app_module.solver_function_name("schedule") == app_module.OPTIMIZE_CPSAT_FUNCTION_NAME
