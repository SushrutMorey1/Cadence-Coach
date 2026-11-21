"""The analysis of evals/run_judge_series.py (no network, no tokens)."""

from evals.run_judge_series import longest_run, percentile, summarise


def _row(case, seconds, label="WRITE", error=None, clock="10:00:00"):
    return {"case": case, "seconds": seconds, "label": label, "error": error, "clock": clock}


def test_percentile_nearest_rank():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50 and percentile(values, 95) == 95 and percentile(values, 99) == 99 and percentile(values, 100) == 100
    assert percentile([0.4], 99) == 0.4


def test_longest_run():
    assert longest_run([False, True, True, False, True]) == 2 and longest_run([]) == 0


def test_summary_counts_stalls_runs_and_unstable_labels():
    rows = [_row("a", 0.3), _row("a", 0.4), _row("b", 2.5), _row("b", 3.4, clock="10:03:00"), _row("c", 0.5, label="REFUSE"),
            _row("c", 0.5, label="WRITE"), _row("d", None, label=None, error="TimeoutError: x", clock="10:05:00")]
    s = summarise(rows)
    assert s["calls"] == 7 and s["ok"] == 6 and len(s["errors"]) == 1
    assert s["over_2s"] == 2 and s["over_3s"] == 1
    assert s["longest_slow_run"] == 2                       # the 2.5 s and 3.4 s calls, in a row
    assert s["unstable_labels"] == {"c": ["REFUSE", "WRITE"]}
    assert ("10:03:00", 3.4, None) in s["slow_calls"] and any(c == "10:05:00" for c, _, _ in s["slow_calls"])
