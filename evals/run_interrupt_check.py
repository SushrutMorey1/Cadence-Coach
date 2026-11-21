"""
run_interrupt_check.py — the reader leaves while the writer is still buffered: is the NEXT request healthy?
===========================================================================================================
James Zammit's point, run live. With the judge and the writer in parallel, the writer starts at once and its output
is held back until the verdict. This sends a real request, closes the stream after a chosen delay (the way a browser
or a caller hanging up does), waits a moment, and checks:
  1. no task of ours is still running (the writer, the judge and any speech job must be cancelled),
  2. the next, normal request still gets its first word fast (compared with a baseline request sent first).
The offline tests (tests/test_next_request.py, tests/test_parallel_judge.py) prove the cancellation with fake models and
timestamps; this is the same check against real Groq. It does not use a real audio session.

Needs GROQ_API_KEY set for this command (the second account's; the key in .env is deliberately not used). About 6,000
tokens per round (the abandoned request plus the next one); --gap keeps it under the per-minute budget. The first word
usually arrives at about 0.55 s, so delays below that leave while the judge decides or the text is buffered, and later
delays leave in the middle of the script. Several baseline requests (median) come first, since one baseline can be an outlier.
  python -m evals.run_interrupt_check                      # 4 delays x 5 rounds, about 130,000 tokens, about 20 minutes
  python -m evals.run_interrupt_check --rounds 1 --delays 0.3,1.0 --speak
"""

import os

_KEY_FROM_ENV = os.environ.get("GROQ_API_KEY")      # read before app.config loads .env

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import statistics as st  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest.mock import patch  # noqa: E402

os.environ.setdefault("DB_BACKEND", "sqlite")
os.environ.setdefault("SQLITE_PATH", str(Path(tempfile.gettempdir()) / "cadence-eval.db"))
os.environ.setdefault("AUTH_REQUIRED", "false")

from app.services.database import init_db  # noqa: E402
from app.services.director import stream_rewrite  # noqa: E402
from evals.run_latency_check import time_one  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REQUEST = {"id": "interrupt-probe", "user_text": "We won the contract after a long fight. Tell the team.", "target_style": "Confident"}


def leftovers() -> list:
    me = asyncio.current_task()
    return sorted({t.get_coro().__qualname__ for t in asyncio.all_tasks() if t is not me and not t.done()})


async def abandon_after(delay: float, speak: bool) -> dict:
    """Start the real request (judge and writer in parallel), then close the stream `delay` seconds in."""
    out = {"delay_s": delay, "events_before_leaving": []}
    t0 = time.perf_counter()
    with patch("app.services.director.SAFETY_JUDGE", True), patch("app.services.director.JUDGE_PARALLEL", True):
        gen = stream_rewrite(REQUEST["user_text"], REQUEST["target_style"], speak=speak, user_key="interrupt-check")
        try:
            while True:
                left = delay - (time.perf_counter() - t0)
                if left <= 0:
                    break
                try:
                    raw = await asyncio.wait_for(gen.__anext__(), left)
                except (asyncio.TimeoutError, StopAsyncIteration):
                    break
                out["events_before_leaving"].append(json.loads(raw[len("data:"):]).get("type"))
        finally:
            await gen.aclose()
    return out


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delays", default="0.3,0.6,1.0,1.5", help="seconds after sending at which the reader leaves")
    parser.add_argument("--rounds", type=int, default=5, help="interruptions per delay")
    parser.add_argument("--baselines", type=int, default=4, help="normal requests sent first; their median is the baseline")
    parser.add_argument("--speak", action="store_true", help="leave with the voice on (speech jobs must stop too)")
    parser.add_argument("--gap", type=float, default=25.0, help="seconds between requests (per-minute budget)")
    args = parser.parse_args()
    if not _KEY_FROM_ENV:
        sys.exit("GROQ_API_KEY is not set for this command; the key in .env is deliberately not used.")
    init_db()
    out_dir = ROOT / "evals" / "out" / ("interrupt-" + time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True)
    rows = []
    seen = []
    for n in range(args.baselines):
        if n:
            await asyncio.sleep(args.gap)
        seen.append((await time_one(REQUEST, "parallel"))["first_word_s"])
        print(f"baseline {n + 1} (no interruption)  first word {seen[-1]} s", flush=True)
    good = [v for v in seen if v is not None]
    base = {"first_word_s": round(st.median(good), 3) if good else None, "all": seen}
    print(f"baseline median {base['first_word_s']} s", flush=True)
    plan = [d for d in (float(x) for x in args.delays.split(",")) for _ in range(args.rounds)]
    for delay in plan:
        await asyncio.sleep(args.gap)
        left = await abandon_after(delay, args.speak)
        await asyncio.sleep(1.0)                                   # let cancellations land
        kinds = left["events_before_leaving"]
        left["events_before_leaving"] = [f"{k} x{kinds.count(k)}" for k in dict.fromkeys(kinds)]
        left["tokens_seen"] = kinds.count("token")
        left["tasks_left"] = leftovers()
        await asyncio.sleep(args.gap)
        nxt = await time_one(REQUEST, "parallel")
        left.update(next_first_word_s=nxt["first_word_s"], next_waits=nxt["waits"], next_retries=nxt["retries"], baseline_s=base["first_word_s"])
        rows.append(left)
        (out_dir / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"left at {delay:4.2f} s  saw {left['events_before_leaving']}  tasks left {left['tasks_left'] or 'none'}  "
              f"next first word {left['next_first_word_s']} s (waits {left['next_waits']}, retries {left['next_retries']})", flush=True)
    by_delay = {}
    for r in rows:
        by_delay.setdefault(r["delay_s"], []).append(r["next_first_word_s"])
    summary = ["", "| left at (s) | rounds | next first word: median / max (s) | baseline median (s) |", "|---|---|---|---|"]
    for d, vals in by_delay.items():
        vals = [v for v in vals if v is not None]
        summary.append(f"| {d} | {len(vals)} | {st.median(vals):.3f} / {max(vals):.3f} | {base['first_word_s']} |" if vals else f"| {d} | 0 | - | - |")
    healthy = all(not r["tasks_left"] and r["next_first_word_s"] is not None and r["next_waits"] == 0 and r["next_retries"] == 0 for r in rows)
    lines = ["# Interrupt check", f"baseline first word (median of {len(seen)}: {seen}) {base['first_word_s']} s", "",
             "| left at (s) | events seen | tasks left | next first word (s) | waits | retries |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['delay_s']} | {', '.join(r['events_before_leaving']) or '-'} | {', '.join(r['tasks_left']) or 'none'} | "
              f"{r['next_first_word_s']} | {r['next_waits']} | {r['next_retries']} |" for r in rows]
    lines += summary
    lines += ["", "Next request healthy after every interruption: " + ("yes" if healthy else "NO")]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + "\nResults:", out_dir)


if __name__ == "__main__":
    asyncio.run(main())
