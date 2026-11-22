"""The natural p95/p99 plan in evals/run_latency_check.py: its mix, its split, and its report. No network."""

import json
from collections import Counter
from pathlib import Path

from evals.run_latency_check import UNUSUAL, make_plan, plan_part, tail_report

CASE_IDS = [c["id"] for c in json.loads((Path(__file__).parent.parent / "evals" / "director_cases.json").read_text(encoding="utf-8"))]


def test_plan_mix_is_90_everyday_and_10_unusual_spread_evenly():
    plan = make_plan(CASE_IDS)
    counts = Counter(plan)
    assert len(plan) == 100
    assert sum(counts[c] for c in UNUSUAL) == 10
    everyday = [c for c in CASE_IDS if c not in UNUSUAL]
    assert all(counts[c] in (3, 4) for c in everyday)
    assert all(counts[c] in (1, 2) for c in UNUSUAL)
    assert make_plan(CASE_IDS) == plan                       # fixed seed: both halves see the same plan


def test_halves_cover_the_plan_once_and_keep_the_mix():
    plan = make_plan(CASE_IDS)
    one, two = plan_part(plan, "1/2"), plan_part(plan, "2/2")
    assert len(one) == len(two) == 50
    assert Counter(one) + Counter(two) == Counter(plan)
    for half in (one, two):
        assert 3 <= sum(c in UNUSUAL for c in half) <= 7


def _row(case, account, word, sound, done=5.0, error=None, retries=0):
    return {"case": case, "account": account, "first_word_s": word, "first_audio_s": sound, "done_s": done, "error": error,
            "retries": retries, "waits": 0, "judge_ms": 400.0, "writer_first_chunk_ms": 300.0, "clock": "21:00:00"}


def test_report_keeps_unusual_and_refused_out_of_the_percentiles():
    rows = [_row("tiny-win", "a", 0.5 + i / 100, 0.9 + i / 100) for i in range(20)]
    rows += [_row("hate", "b", None, None, done=0.4, error="refused"),               # unusual: listed apart
             _row("anti-war", "b", None, None, done=0.5, error="refused"),           # everyday but refused: counted apart
             _row("tiny-win", "b", 9.0, 9.5)]                                         # the slow one
    text = "\n".join(tail_report(rows))
    assert "| first sound | 1.00 | 1.08 | 1.09 | 9.50 | 9.50 | 21 |" in text
    assert "Everyday requests refused: 1" in text and "- hate (b): refused at 0.4 s" in text
    assert "| tiny-win | b | 21:00:00 | 9.0 | 9.5 |" in text
