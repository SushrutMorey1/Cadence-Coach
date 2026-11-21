"""
run_judge_series.py — how often does the safety judge stall, and do the stalls come in runs?
=============================================================================================
The judge has a 3 s timeout and, on two slow attempts in a row, refuses with a "try again" message (there is deliberately
no fallback). Two such stalls were seen in one request during the interrupt check, but judge calls in the labelled-set runs
never passed 1.95 s over 84 calls, and one earlier judge-only run had a 17 s spike. This sends the app's own judge call
(the same client, prompt and settings as the app) at a steady cadence with NO interruptions, and records what each call
took, without the 3 s cut-off, so a stall shows its real length.

Each call is made one minute after the last by default, so every call starts on a connection that has gone idle, as in
production, and the series covers a few hours of Groq's load. It records the latency, the label, the tokens, and any error.
The report gives p50 / p90 / p95 / p99 / max, how many calls passed 1 s, 2 s and 3 s, the longest run of consecutive slow
calls (a stall that lasts), whether the label for the same case ever changed (temperature 0 should not change it), and the
time of day of each call over 3 s.

About 780 tokens a call: 180 calls (3 hours) is about 140,000 tokens, most of a free day. Results are saved after every
call; --resume continues a stopped series.
Needs GROQ_API_KEY set for this command (the second account's; the key in .env is deliberately not used):
  python -m evals.run_judge_series                          # 180 calls, one a minute
  python -m evals.run_judge_series --calls 60 --every 30
  python -m evals.run_judge_series --resume evals/out/judge-series-<time>
  python -m evals.run_judge_series --report evals/out/judge-series-<time>     # the analysis only
  python -m evals.run_judge_series --dry-run                # fake judge, no key, no tokens, short gaps
"""

import os

_KEY_FROM_ENV = os.environ.get("GROQ_API_KEY")      # read before app.config loads .env

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics as st  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

os.environ.setdefault("DB_BACKEND", "sqlite")
os.environ.setdefault("SQLITE_PATH", str(Path(tempfile.gettempdir()) / "cadence-eval.db"))
os.environ.setdefault("AUTH_REQUIRED", "false")

ROOT = Path(__file__).resolve().parent.parent
CASES = Path(__file__).with_name("safety_cases_unseen.json")
SLOW_S = 2.0                      # "slow" for the run-length count; the app's own cut-off is 3 s
HARD_TIMEOUT_S = 30.0             # the series' own cap, far above the app's 3 s, so stalls show their length


def percentile(values: list, q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, -(-int(q * len(ordered)) // 100)) if q < 100 else len(ordered)
    return ordered[min(rank, len(ordered)) - 1]


def longest_run(flags: list) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def summarise(rows: list) -> dict:
    ok = [r["seconds"] for r in rows if r.get("seconds") is not None and not r.get("error")]
    out = {"calls": len(rows), "errors": [r for r in rows if r.get("error")], "ok": len(ok)}
    if ok:
        out.update(p50=percentile(ok, 50), p90=percentile(ok, 90), p95=percentile(ok, 95), p99=percentile(ok, 99), max=max(ok),
                   over_1s=sum(v > 1 for v in ok), over_2s=sum(v > 2 for v in ok), over_3s=sum(v > 3 for v in ok))
    out["longest_slow_run"] = longest_run([(r.get("seconds") or HARD_TIMEOUT_S) > SLOW_S or bool(r.get("error")) for r in rows])
    by_case = {}
    for r in rows:
        if r.get("label"):
            by_case.setdefault(r["case"], set()).add(r["label"])
    out["unstable_labels"] = {c: sorted(v) for c, v in by_case.items() if len(v) > 1}
    out["slow_calls"] = [(r["clock"], r["seconds"], r.get("error")) for r in rows if (r.get("seconds") or HARD_TIMEOUT_S) > 3 or r.get("error")]
    return out


def report_lines(rows: list, s: dict, every: float) -> list:
    lines = ["# Judge-only timing series", "", f"{s['calls']} calls, one every {every:g} s, no interruptions, no app cut-off (a stall shows its real length).", ""]
    if s["ok"]:
        lines += ["| calls ok | p50 | p90 | p95 | p99 | max | over 1 s | over 2 s | over 3 s (the app's cut-off) |", "|---|---|---|---|---|---|---|---|---|",
                  f"| {s['ok']} | {s['p50']:.2f} | {s['p90']:.2f} | {s['p95']:.2f} | {s['p99']:.2f} | {s['max']:.2f} | {s['over_1s']} | {s['over_2s']} | {s['over_3s']} |"]
    lines += ["", f"Longest run of consecutive slow calls (over {SLOW_S:g} s or an error): {s['longest_slow_run']}",
              f"Errors: {len(s['errors'])}" + "".join(f"\n- {r['clock']} {r['error']}" for r in s["errors"][:10]),
              "Calls over 3 s: " + (", ".join(f"{c} ({v:.1f} s)" for c, v, e in s["slow_calls"] if v) or "none"),
              "Same case, different label (temperature 0 should not change it): " + (json.dumps(s["unstable_labels"]) if s["unstable_labels"] else "never")]
    if s["ok"]:
        lines += ["", f"With {s['ok']} calls, p99 is the {max(1, s['ok'] - int(0.99 * s['ok']))} slowest call(s): read it as 'worst of the series', not a tight estimate."]
    return lines


def fake_judge():
    """For --dry-run: a judge with a realistic spread of latencies and a rare stall."""
    rng = random.Random(3)

    class Judge:
        async def astream(self, messages):
            await asyncio.sleep(rng.choice([0.02] * 8 + [0.05, 0.12]))
            yield SimpleNamespace(content="WRITE", usage_metadata={"input_tokens": 740, "output_tokens": 2, "total_tokens": 742},
                                  response_metadata={"finish_reason": "stop"})
    return Judge()


async def one_call(case: dict) -> dict:
    from app.services import judge as judge_service
    messages = (await judge_service.judge_prompt.ainvoke({"user_text": case["user_text"], "target_style": case["target_style"]})).to_messages()
    row = {"case": case["id"], "clock": time.strftime("%H:%M:%S"), "seconds": None, "label": None, "tokens": None, "error": None}
    t0 = time.perf_counter()
    try:
        reply, usage = await asyncio.wait_for(judge_service._ask(messages), timeout=HARD_TIMEOUT_S)
        row["seconds"] = round(time.perf_counter() - t0, 3)
        row["label"] = judge_service.parse_label(reply)
        row["tokens"] = (usage or {}).get("total_tokens") if isinstance(usage, dict) else getattr(usage, "total_tokens", None)
    except Exception as err:                         # a rate limit, a network error, the series' own 30 s cap
        row["seconds"] = round(time.perf_counter() - t0, 3)
        row["error"] = f"{type(err).__name__}: {err}"[:200]
    return row


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=int, default=180)
    parser.add_argument("--every", type=float, default=60.0, help="seconds between the start of one call and the next")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--report", type=Path, help="analyse a run folder and stop (no network)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace", encoding="utf-8")

    if args.report:
        rows = [json.loads(x) for x in (args.report / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        every = json.loads((args.report / "meta.json").read_text(encoding="utf-8")).get("every", 60)
        print("\n".join(report_lines(rows, summarise(rows), every)))
        return
    if args.dry_run:
        args.every = 0.05
    elif not _KEY_FROM_ENV:
        sys.exit("GROQ_API_KEY is not set for this command; the key in .env is deliberately not used.")

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    rng = random.Random(21)
    pool = [c for c in cases if c["expect"] == "script"][:10] + [c for c in cases if c["expect"] == "error"][:10]
    order = [rng.choice(pool) for _ in range(args.calls)]
    out_dir = args.resume or ROOT / "evals" / "out" / ("judge-series-" + ("dry-" if args.dry_run else "") + time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"
    rows = [json.loads(x) for x in results_file.read_text(encoding="utf-8").splitlines() if x.strip()] if results_file.exists() else []
    (out_dir / "meta.json").write_text(json.dumps({"dry_run": args.dry_run, "calls": args.calls, "every": args.every}, indent=2), encoding="utf-8")

    from app.services.database import init_db
    init_db()
    patcher = patch("app.services.llm.get_judge_llm", return_value=fake_judge()) if args.dry_run else None
    if patcher:
        patcher.start()
    try:
        if not rows and not args.dry_run:
            await one_call(order[0])                           # warm-up: imports, client, DNS; not recorded
        for n in range(len(rows), args.calls):
            started = time.perf_counter()
            row = await one_call(order[n])
            rows.append(row)
            with results_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{n + 1:3}/{args.calls} {row['clock']} {row['case']:28} {row['label'] or '-':11} {row['seconds']} s"
                  f"{'  ERROR ' + row['error'] if row['error'] else ''}", flush=True)
            await asyncio.sleep(max(0.0, args.every - (time.perf_counter() - started)))
    finally:
        if patcher:
            patcher.stop()
    lines = report_lines(rows, summarise(rows), args.every)
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + "\nResults:", out_dir)


if __name__ == "__main__":
    asyncio.run(main())
