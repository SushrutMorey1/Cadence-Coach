"""The planning and analysis of evals/run_disconnect_check.py (no network, no server, no tokens)."""

from evals.run_disconnect_check import ARMS, analyse, bootstrap_median_diff, make_plan


def test_plan_has_every_arm_each_round_and_is_repeatable():
    plan = make_plan(6)
    assert len(plan) == 18
    for r in range(6):
        assert sorted(s["arm"] for s in plan if s["round"] == r) == sorted(ARMS)
    assert plan == make_plan(6)                       # the same plan on every run, so a resumed run lines up
    assert [s["arm"] for s in plan] != ARMS * 6       # shuffled, not a fixed order


def _rows(finish, status, mid, tasks_left=(), failed=()):
    rows = []
    for arm, vals in (("finish", finish), ("leave_status", status), ("leave_mid", mid)):
        for i, v in enumerate(vals):
            rows.append({"round": i, "arm": arm, "probe_first_word_s": None if (arm, i) in failed else v,
                         "tasks_left": ["x"] if (arm, i) in tasks_left else [], "probe_new_conns": 0})
    return rows


def test_harmless_when_no_slowdown_and_nothing_left():
    base = [0.60, 0.62, 0.65, 0.61, 0.63, 0.64, 0.62, 0.60]
    result = analyse(_rows(base, base, base))
    assert result["harmless"] and not result["notes"]


def test_a_slower_next_request_is_a_finding():
    base = [0.60, 0.62, 0.65, 0.61, 0.63, 0.64, 0.62, 0.60]
    slow = [v + 0.4 for v in base]
    result = analyse(_rows(base, slow, base))
    assert not result["harmless"] and any("leave_status" in n and "slower" in n for n in result["notes"])


def test_a_leftover_task_or_extra_failure_is_a_finding():
    base = [0.60, 0.62, 0.65, 0.61, 0.63, 0.64, 0.62, 0.60]
    assert not analyse(_rows(base, base, base, tasks_left={("leave_mid", 2)}))["harmless"]
    assert not analyse(_rows(base, base, base, failed={("leave_status", 1)}))["harmless"]


def test_too_few_probes_is_not_a_pass():
    result = analyse(_rows([0.6, 0.6], [0.6, 0.6], [0.6, 0.6]))
    assert not result["harmless"] and any("too few" in n for n in result["notes"])


def test_bootstrap_interval_contains_the_difference():
    diff, lo, hi = bootstrap_median_diff([1.0, 1.1, 1.2, 1.0, 1.1], [0.6, 0.7, 0.6, 0.65, 0.6])
    assert lo <= diff <= hi and diff > 0.3
