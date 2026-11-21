"""
run_disconnect_check.py — a real client hangs up: is the NEXT request still healthy?
====================================================================================
Answers James Zammit's question about a caller interrupting while the writer is buffered, as a controlled experiment
through the real web server (the in-process check in run_interrupt_check.py closes the stream from inside the program,
which is not what a browser does).

What it does: starts the real app (uvicorn, in this process), then repeats rounds of three arms in a shuffled order:
  finish         the request runs to its end (the control)
  leave_status   the client closes the connection at the first `status` event (the judge is still deciding)
  leave_mid      the client closes the connection after --mid-tokens `token` events (in the middle of the script)
After each arm, a normal "probe" request (a different case) runs to its end and its first word is the measurement.

What it records per round: tasks of the server left running 1.5 s after the hang-up; the probe's first word, and whether
it failed (an `error` event or no token); how many NEW connections to Groq the probe had to open (the suspected cause of a
slower next request: a hung-up stream closes the pooled connection); and Groq's remaining-tokens header before and after
the round, to see whether cancelled requests are still charged (exploratory: the header is a per-minute window).

Verdict rule, fixed before any run: the hang-up is harmless if (1) no server task is left in any round, (2) no probe fails
more often than in the control arm, and (3) the upper end of the 95% bootstrap interval of (median probe first word after
a hang-up minus the control's median) is below --tolerance (default 0.15 s). Anything else is reported as a finding.
With 20 rounds per arm it can detect a shift of about 0.15 to 0.2 s; it cannot detect a failure rate of a few percent.

Needs GROQ_API_KEY set for this command (the second account's; the key in .env is deliberately not used). Azure's key comes
from .env as in the app (only with --speak). The results are saved after every round, so a run can be stopped and continued:
  python -m evals.run_disconnect_check                       # 20 rounds x 3 arms, about 6,500 tokens per round, 25 s gaps
  python -m evals.run_disconnect_check --resume evals/out/disconnect-<time>
  python -m evals.run_disconnect_check --gap 2               # on a paid tier
  python -m evals.run_disconnect_check --limit 20            # stop after 20 rows this session (a day's allowance); continue with --resume
  python -m evals.run_disconnect_check --speak               # voice on: cancelled speech jobs too (Azure speech; the script still costs Groq tokens)
  python -m evals.run_disconnect_check --report evals/out/disconnect-<time>     # the analysis only, no network
  python -m evals.run_disconnect_check --dry-run             # fake models, no key, no tokens (tests the harness)
"""

import os

_KEY_FROM_ENV = os.environ.get("GROQ_API_KEY")      # read before app.config loads .env

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import socket  # noqa: E402
import statistics as st  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

os.environ.setdefault("DB_BACKEND", "sqlite")
os.environ.setdefault("SQLITE_PATH", str(Path(tempfile.gettempdir()) / "cadence-eval.db"))
os.environ["AUTH_REQUIRED"] = "false"
os.environ["STARTUP_CHECKS"] = "0"
os.environ["RATE_LIMIT_TOKENS_PER_HOUR"] = "100000000"      # the app's own per-user budget must not interfere

ROOT = Path(__file__).resolve().parent.parent
CASES = Path(__file__).with_name("director_cases.json")
CASE_IDS = ["tiny-win", "vague-professional", "boxing-pep", "technical-explainer", "wedding-toast"]
ARMS = ["finish", "leave_status", "leave_mid"]
IGNORED_TASKS = ("IocpProactor.accept", "Server.serve", "Server.main_loop", "Server.startup", "LifespanOn.main")   # the server's own, not a request's
SETTLE_S = 1.5                       # let cancellations land before counting the server's tasks


# ---------------------------------------------------------------- plan and analysis (pure, tested offline)

def make_plan(rounds: int, seed: int = 11) -> list:
    """Rounds of the three arms, each block shuffled, so a slow minute on Groq does not land on one arm."""
    rng = random.Random(seed)
    plan = []
    for r in range(rounds):
        order = ARMS[:]
        rng.shuffle(order)
        plan += [{"round": r, "arm": arm, "case": CASE_IDS[(3 * r + i) % len(CASE_IDS)]} for i, arm in enumerate(order)]
    return plan


def bootstrap_median_diff(a: list, b: list, resamples: int = 5000, seed: int = 5) -> tuple:
    """Median(a) - median(b) and its 95% percentile bootstrap interval."""
    rng = random.Random(seed)
    diffs = sorted(st.median(rng.choices(a, k=len(a))) - st.median(rng.choices(b, k=len(b))) for _ in range(resamples))
    return st.median(a) - st.median(b), diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]


def analyse(rows: list, tolerance: float = 0.15) -> dict:
    """Per-arm summary and the verdict, from the saved rows."""
    out = {"arms": {}, "tolerance": tolerance}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        good = [r["probe_first_word_s"] for r in mine if r.get("probe_first_word_s") is not None]
        out["arms"][arm] = {
            "rounds": len(mine), "probe_ok": len(good), "probe_failed": len(mine) - len(good),
            "median_s": round(st.median(good), 3) if good else None, "max_s": max(good) if good else None,
            "tasks_left_rounds": sum(1 for r in mine if r.get("tasks_left")),
            "new_conns_mean": round(st.mean(r["probe_new_conns"] for r in mine if r.get("probe_new_conns") is not None), 2)
            if any(r.get("probe_new_conns") is not None for r in mine) else None,
        }
    control = [r["probe_first_word_s"] for r in rows if r["arm"] == "finish" and r.get("probe_first_word_s") is not None]
    verdict, notes = True, []
    if any(a["tasks_left_rounds"] for a in out["arms"].values()):
        verdict = False
        notes.append("a server task was still running after a hang-up in at least one round")
    ctrl_fail = out["arms"]["finish"]["probe_failed"]
    for arm in ("leave_status", "leave_mid"):
        a = out["arms"][arm]
        a["diff_vs_control"] = None
        if a["probe_failed"] > ctrl_fail:
            verdict = False
            notes.append(f"{arm}: {a['probe_failed']} probe failures against {ctrl_fail} in the control")
        good = [r["probe_first_word_s"] for r in rows if r["arm"] == arm and r.get("probe_first_word_s") is not None]
        if len(good) >= 5 and len(control) >= 5:
            d, lo, hi = bootstrap_median_diff(good, control)
            a["diff_vs_control"] = {"median_diff_s": round(d, 3), "ci95": [round(lo, 3), round(hi, 3)]}
            if hi >= tolerance:
                verdict = False
                if d > 0:
                    notes.append(f"{arm}: next request slower than the control by {d:.3f} s (95% interval {lo:.3f} to {hi:.3f}; tolerance {tolerance})")
                else:
                    notes.append(f"{arm}: no slowdown seen (median difference {d:+.3f} s) but the 95% interval {lo:.3f} to {hi:.3f} is still too wide to rule out {tolerance} s: more rounds needed")
        else:
            notes.append(f"{arm}: too few probes to compare (need 5 or more in each arm)")
    out["harmless"] = verdict and not any("too few" in n for n in notes)
    out["notes"] = notes
    return out


def report_lines(rows: list, result: dict) -> list:
    lines = ["# Disconnect check", "", f"{len(rows)} rounds saved. Probe = a normal request after the hang-up; first word in seconds.", "",
             "| arm | rounds | probes ok | probes failed | median | max | rounds with tasks left | new Groq connections per probe | median diff vs control (95% interval) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, a in result["arms"].items():
        d = a.get("diff_vs_control")
        lines.append(f"| {arm} | {a['rounds']} | {a['probe_ok']} | {a['probe_failed']} | {a['median_s']} | {a['max_s']} | {a['tasks_left_rounds']} | "
                     f"{a['new_conns_mean']} | {('%+.3f (%.3f to %.3f)' % (d['median_diff_s'], *d['ci95'])) if d else '-'} |")
    lines += ["", f"Harmless by the rule fixed in advance (tolerance {result['tolerance']} s): **{'yes' if result['harmless'] else 'NO or not yet decided'}**"]
    lines += [f"- {n}" for n in result["notes"]]
    charged = [r for r in rows if r.get("charged_tokens_est") is not None]
    if charged:
        lines += ["", "Tokens Groq seems to have charged for the first request of the round (exploratory: remaining-tokens header drop, "
                  "plus the per-minute refill over the elapsed time):", "", "| arm | rounds | median estimate |", "|---|---|---|"]
        for arm in ARMS:
            vals = [r["charged_tokens_est"] for r in charged if r["arm"] == arm]
            if vals:
                lines.append(f"| {arm} | {len(vals)} | {st.median(vals):.0f} |")
    failures = [r for r in rows if r.get("probe_first_word_s") is None]
    if failures:
        lines += ["", "Failed probes:"] + [f"- round {r['round']} {r['arm']}: {r.get('probe_error') or 'no token'}" for r in failures]
    return lines


# ---------------------------------------------------------------- the live run

class ConnectionCounter:
    """Counts new network connections to anything that is not localhost (the app's own calls to Groq)."""

    def __init__(self):
        self.count, self.ok = 0, False
        try:
            from httpcore._backends.anyio import AnyIOBackend
            original = AnyIOBackend.connect_tcp
            counter = self

            async def counting(self_, host, *args, **kwargs):
                if host not in ("127.0.0.1", "localhost"):
                    counter.count += 1
                return await original(self_, host, *args, **kwargs)

            AnyIOBackend.connect_tcp = counting
            self.ok = True
        except Exception:                       # a different httpcore layout: the column is left empty
            pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def start_server():
    import uvicorn
    from app.main import app
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on", timeout_graceful_shutdown=3))
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            return server, task, port
        await asyncio.sleep(0.05)
    raise RuntimeError("the server did not start")


def audio_names(events: list) -> list:
    return [e["url"].rsplit("/", 1)[-1] for e in events if e.get("type") == "audio_segment" and e.get("ok") and e.get("url")]


async def one_request(port: int, case: dict, arm: str, speak: bool, mid_tokens: int) -> dict:
    """One real HTTP request. `arm` decides where the client hangs up (finish = never)."""
    import httpx
    path = "/api/rewrite-and-speak/stream" if speak else "/api/rewrite/stream"
    out = {"first_word_s": None, "left": False, "events": {}, "error": None, "audio": []}
    t0 = time.perf_counter()
    client = httpx.AsyncClient(timeout=httpx.Timeout(90.0))            # a fresh connection per request, like a new browser tab
    try:
        async with client.stream("POST", f"http://127.0.0.1:{port}{path}", json={"user_text": case["user_text"], "target_style": case["target_style"]}) as resp:
            if resp.status_code != 200:
                out["error"] = f"HTTP {resp.status_code}"
                return out
            tokens = 0
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                kind = event.get("type")
                out["events"][kind] = out["events"].get(kind, 0) + 1
                if kind == "audio_segment" and event.get("ok") and event.get("url"):
                    out["audio"].append(event["url"].rsplit("/", 1)[-1])
                if kind == "token":
                    tokens += 1
                    if out["first_word_s"] is None:
                        out["first_word_s"] = round(time.perf_counter() - t0, 3)
                if kind == "error":
                    out["error"] = (event.get("message") or "")[:120]
                if (arm == "leave_status" and kind == "status") or (arm == "leave_mid" and tokens >= mid_tokens):
                    out["left"] = True
                    break
                if kind == "done":
                    break
    finally:
        await client.aclose()                                          # closes the socket: a real hang-up
    return out


async def groq_remaining(model: str, key: str) -> tuple:
    """Remaining tokens this minute and the limit, from the headers of a one-token call. (None, None) if it fails."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                             json={"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
        return int(r.headers["x-ratelimit-remaining-tokens"]), int(r.headers["x-ratelimit-limit-tokens"])
    except Exception:
        return None, None


def fake_models():
    """For --dry-run: a judge that says WRITE after 0.3 s and a writer that streams a script in small chunks."""
    class Judge:
        async def astream(self, messages):
            await asyncio.sleep(0.3)
            yield SimpleNamespace(content="WRITE", usage_metadata={"input_tokens": 740, "output_tokens": 2, "total_tokens": 742},
                                  response_metadata={"finish_reason": "stop"})

    class Writer:
        async def astream(self, prompt_value):
            text = "[calm] We shipped on time and the team did it together. " * 10
            for i in range(0, len(text), 5):
                await asyncio.sleep(0.01)
                last = i + 5 >= len(text)
                yield SimpleNamespace(content=text[i:i + 5], usage_metadata={"input_tokens": 900, "output_tokens": 300, "total_tokens": 1200} if last else None,
                                      response_metadata={"finish_reason": "stop"} if last else {})
    return Judge(), Writer()


async def run_round(port: int, step: dict, args, cases: dict, counter: ConnectionCounter, model: str, key: str) -> dict:
    case = cases[step["case"]]
    probe_case = cases[CASE_IDS[(CASE_IDS.index(step["case"]) + 1) % len(CASE_IDS)]]
    row = dict(step)
    before = await groq_remaining(model, key) if args.headers else (None, None)
    t_before = time.time()
    tasks_before = set(asyncio.all_tasks())
    first = await one_request(port, case, step["arm"], args.speak, args.mid_tokens)
    await asyncio.sleep(SETTLE_S)
    left = [t.get_coro().__qualname__ for t in asyncio.all_tasks() if t not in tasks_before and not t.done() and t is not asyncio.current_task()]
    left = [name for name in left if not name.startswith(IGNORED_TASKS)]
    after = await groq_remaining(model, key) if args.headers else (None, None)
    t_after = time.time()
    row.update(left=first["left"], events=first["events"], first_first_word_s=first["first_word_s"], tasks_left=sorted(set(left)))
    if before[0] is not None and after[0] is not None:
        refill = before[1] / 60.0 * (t_after - t_before)
        row["charged_tokens_est"] = round(before[0] - after[0] + refill)
    await asyncio.sleep(args.gap)
    conns0 = counter.count
    probe = await one_request(port, probe_case, "finish", args.speak, args.mid_tokens)
    row.update(probe_case=probe_case["id"], probe_first_word_s=probe["first_word_s"], probe_error=probe["error"],
               probe_new_conns=(counter.count - conns0) if counter.ok else None)
    if args.speak:
        from app.config import AUDIO_OUTPUT_DIR
        for name in first["audio"] + probe["audio"]:
            try:
                (Path(AUDIO_OUTPUT_DIR) / name).unlink()
            except OSError:
                pass
    return row


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=20, help="rounds per arm")
    parser.add_argument("--mid-tokens", type=int, default=20, help="tokens seen before the leave_mid client hangs up")
    parser.add_argument("--gap", type=float, default=25.0, help="seconds between requests (per-minute budget; 2 on a paid tier)")
    parser.add_argument("--tolerance", type=float, default=0.15, help="the largest acceptable slowdown of the next request, in seconds")
    parser.add_argument("--speak", action="store_true", help="voice on: cancelled speech jobs too (needs the Azure key from .env)")
    parser.add_argument("--no-headers", dest="headers", action="store_false", help="skip the Groq remaining-tokens probes")
    parser.add_argument("--limit", type=int, help="stop after this many new rows in this session (the free tier's daily allowance); continue later with --resume")
    parser.add_argument("--resume", type=Path, help="a run folder under evals/out to continue")
    parser.add_argument("--report", type=Path, help="analyse a run folder and stop (no network)")
    parser.add_argument("--dry-run", action="store_true", help="fake models: no key, no tokens, short gaps")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace", encoding="utf-8")

    if args.report:
        rows = [json.loads(x) for x in (args.report / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        lines = report_lines(rows, analyse(rows, args.tolerance))
        print("\n".join(lines))
        return
    if args.dry_run:
        args.gap, args.headers = 0.2, False
    elif not _KEY_FROM_ENV:
        sys.exit("GROQ_API_KEY is not set for this command; the key in .env is deliberately not used.")

    plan = make_plan(args.rounds)
    out_dir = args.resume or ROOT / "evals" / "out" / ("disconnect-" + ("dry-" if args.dry_run else "") + time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"
    rows = [json.loads(x) for x in results_file.read_text(encoding="utf-8").splitlines() if x.strip()] if results_file.exists() else []
    (out_dir / "meta.json").write_text(json.dumps({"dry_run": args.dry_run, "speak": args.speak, "rounds": args.rounds, "gap": args.gap,
                                                    "mid_tokens": args.mid_tokens, "tolerance": args.tolerance}, indent=2), encoding="utf-8")
    cases = {c["id"]: c for c in json.loads(CASES.read_text(encoding="utf-8"))}
    from app.config import LLM_MODEL
    from app.services.database import init_db
    init_db()
    counter = ConnectionCounter()

    patches = []
    if args.dry_run:
        judge, writer = fake_models()
        patches = [patch("app.services.llm.get_judge_llm", return_value=judge), patch("app.services.llm.get_llm", return_value=writer)]
    for p in patches:
        p.start()
    server, server_task, port = await start_server()
    try:
        if not rows:
            await one_request(port, cases[CASE_IDS[0]], "finish", False, args.mid_tokens)      # warm-up, not recorded
            await asyncio.sleep(args.gap)
        done_now = 0
        for step in plan[len(rows):]:
            if args.limit is not None and done_now >= args.limit:
                print(f"stopped after {done_now} rows as asked; continue with --resume {out_dir}", flush=True)
                break
            done_now += 1
            await asyncio.sleep(args.gap)
            row = await run_round(port, step, args, cases, counter, LLM_MODEL, _KEY_FROM_ENV or "")
            rows.append(row)
            with results_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"round {step['round']:2} {step['arm']:13} left {str(row['left']):5} tasks left {row['tasks_left'] or 'none'}  "
                  f"probe first word {row['probe_first_word_s']} s  new conns {row['probe_new_conns']}"
                  f"{'  ERROR ' + str(row['probe_error']) if row['probe_error'] else ''}", flush=True)
    finally:
        server.should_exit = True
        await server_task
        for p in patches:
            p.stop()
    lines = report_lines(rows, analyse(rows, args.tolerance))
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + "\nResults:", out_dir)


if __name__ == "__main__":
    asyncio.run(main())
