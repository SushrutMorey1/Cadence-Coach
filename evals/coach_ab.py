"""
coach_ab.py — Blind A/B of the Coach: today's version against the measured timeline
======================================================================================
  A (today)  Whisper transcript + today's metrics (filler regex, segment pauses) + coach prompt v1
  B (new)    CrisperWhisper (Nyra; long recordings in parallel pieces) + validated timeline + prompt v2

Both sides are generated fresh in the same run, from cached transcriptions (so only the coach's LLM calls
cost anything). Each side gets exactly what the app would give it: the same metric keys the page forwards,
the same prompt code.

Recordings, reported separately and combined:
  own   the owner's practice clips (evals/coach_clips/)
  ami   the four AMI meeting excerpts (evals/out/coach_data/ami/)

    GROQ_API_KEY=... python -m evals.coach_ab generate     # second Groq account; ~4k tokens per coach call
    python -m evals.coach_ab facts                          # offline: are cited numbers grounded and correct?
    python -m evals.coach_ab blind                          # judge pairs.json + the owner's listening sheets
    (the coach-judge agent reads pairs.json; save its JSON reply as judge_verdicts.json; the owner fills
     owner/answers.csv)
    python -m evals.coach_ab results                        # who won, per set and combined

Outputs: evals/out/coach_ab/ (git-ignored).
"""

import argparse
import asyncio
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

_GROQ_KEY_FROM_ENV = os.environ.get("GROQ_API_KEY")      # read before app.config loads .env

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.models.schemas import CoachResponse  # noqa: E402
from app.prompts.coach import coach_prompt_for  # noqa: E402
from app.services import stt  # noqa: E402
from app.services.speech_tokens import FALLBACK_FILLERS  # noqa: E402
from app.utils.parsing import parse_llm_json  # noqa: E402
from evals import coach_score, coach_stt  # noqa: E402

OUT = ROOT / "evals" / "out" / "coach_ab"
OWN = ROOT / "evals" / "coach_clips"
AMI = ROOT / "evals" / "out" / "coach_data" / "ami"
SEED = 2026
DEFAULT_CONTEXT = "Not provided — infer from the text."
# the keys frontend/app.js speechMetricsFrom forwards to the coach
FRONTEND_KEYS = ("wpm", "wpm_rating", "duration_sec", "word_count", "filler_count", "filler_rate_pct", "filler_words",
                 "repeated_words", "long_pauses", "longest_pause_sec", "fastest_stretch", "disfluencies", "timeline_text")


# ── what each side receives ─────────────────────────────────────────

def recordings() -> list:
    items = [("own", p) for p in sorted(OWN.glob("*.flac"))]
    items += [("ami", p) for p in sorted(AMI.glob("*.wav"))]
    return items


def today_metrics(whisper_body: dict) -> dict:
    """The Whisper path of services/stt.transcribe_audio, recomputed from a cached response (same functions)."""
    text = whisper_body.get("text") or ""
    duration = whisper_body.get("duration")
    word_count = len(text.split())
    wpm = round(word_count / duration * 60, 1) if duration else 0.0
    fillers = stt.detect_fillers(text)
    segments = [{"start": s.get("start", 0), "end": s.get("end", 0), "text": s.get("text", "")}
                for s in whisper_body.get("segments") or []]
    timing = stt.analyze_segments(segments)
    rate = round(fillers["total"] / word_count * 100, 1) if word_count else 0.0
    return {"text": text, "duration_sec": duration, "word_count": word_count, "wpm": wpm,
            "wpm_rating": stt._rate_wpm(wpm), "filler_words": fillers["counts"], "filler_count": fillers["total"],
            "filler_rate_pct": rate, "repeated_words": fillers["repeated_words"],
            "long_pauses": timing["long_pauses"], "longest_pause_sec": timing["longest_pause_sec"],
            "fastest_stretch": timing["fastest_stretch"]}


def new_metrics(nyra_body: dict, audio: Path) -> dict:
    body = {k: v for k, v in nyra_body.items() if k != "_meta"}
    return stt.nyra_result(body, audio.read_bytes(), nyra_body.get("_meta"))


def nyra_source(audio: Path) -> str:
    """The whole-file transcription, as the app sends it since 3 Dec (NYRA_PIECE_SEC=0); split ones only as a fallback."""
    for source in ["nyra-live"] + sorted(p.name for p in coach_stt.OUT.glob("nyra-live-pieces*")):
        if coach_stt.cache_path(source, audio).exists():
            return source
    return ""


def side_inputs(audio: Path) -> dict:
    out = {}
    wcache = coach_stt.cache_path("whisper", audio)
    if wcache.exists():
        r = today_metrics(json.loads(wcache.read_text(encoding="utf-8")))
        out["A"] = {"stt": "whisper", "prompt": "v1", "user_text": r["text"],
                    "metrics": {k: r[k] for k in FRONTEND_KEYS if r.get(k) is not None}}
    src = nyra_source(audio)
    if src:
        r = new_metrics(json.loads(coach_stt.cache_path(src, audio).read_text(encoding="utf-8")), audio)
        out["B"] = {"stt": src, "prompt": "v2", "user_text": r["text"],
                    "metrics": {k: r[k] for k in FRONTEND_KEYS if r.get(k) is not None}}
    return out


# ── generation ──────────────────────────────────────────────────────

async def _coach_once(llm, side: dict) -> tuple:
    from app.services.llm import rate_limit_wait_seconds

    prompt, describe = coach_prompt_for(side["prompt"])
    metrics_text = describe(side["metrics"])
    value = await prompt.ainvoke({"user_text": side["user_text"], "context": DEFAULT_CONTEXT,
                                  "speech_metrics": metrics_text})
    for attempt in range(1, 11):
        started = time.perf_counter()
        try:
            msg = await llm.ainvoke(value)
        except Exception as exc:
            wait = rate_limit_wait_seconds(exc)
            if wait is None or attempt == 10:
                raise
            # The free tier also caps OUTPUT at 1,000 tokens a minute and a coach answer is ~850, so short
            # retry-after hints keep failing (3 Dec); wait out the whole window instead.
            if "output tokens per minute" in str(exc).lower():
                wait = max(wait, 61.0)
            print(f"    Groq rate limit: waiting {wait:.0f} s (visible, not silent)", flush=True)
            await asyncio.sleep(wait + 1)
            continue
        seconds = time.perf_counter() - started
        try:
            output = CoachResponse(**parse_llm_json(msg.content)).model_dump()
            usage = getattr(msg, "usage_metadata", None) or {}
            return output, metrics_text, round(seconds, 2), usage.get("total_tokens")
        except Exception as exc:
            print(f"    unreadable coach answer ({type(exc).__name__}); asking again", flush=True)
    raise RuntimeError("coach answer unreadable after retries")


def cmd_generate(args) -> int:
    if not _GROQ_KEY_FROM_ENV:
        print("GROQ_API_KEY is not set for this command (second account); the key in .env is deliberately not used.")
        return 1
    from langchain_groq import ChatGroq

    llm = ChatGroq(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, max_tokens=config.LLM_MAX_TOKENS,
                   api_key=_GROQ_KEY_FROM_ENV, max_retries=0)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    done = {(r["clip"], r["side"]) for r in results}
    rng = random.Random(SEED)
    missing_inputs, jobs = [], []
    for group, audio in recordings():
        sides = side_inputs(audio)
        for need in ("A", "B"):
            if need not in sides:
                missing_inputs.append(f"{audio.name} ({'Whisper' if need == 'A' else 'Nyra'} transcript)")
        order = [s for s in ("A", "B") if s in sides and (audio.name, s) not in done]
        rng.shuffle(order)                         # neither side always goes first
        jobs += [(group, audio, side_name, sides[side_name]) for side_name in order]

    async def run_all():
        # One event loop for every call: the Groq client's connections belong to the loop that opened them
        # (a fresh asyncio.run per call failed with "Event loop is closed" on 2 Dec).
        for group, audio, side_name, side in jobs:
            print(f"  {group} {audio.name} side {side_name} ({side['stt']}, prompt {side['prompt']}) ...", flush=True)
            output, metrics_text, seconds, tokens = await _coach_once(llm, side)
            results.append({"group": group, "clip": audio.name, "side": side_name, "stt": side["stt"],
                            "prompt": side["prompt"], "user_text": side["user_text"], "metrics": side["metrics"],
                            "metrics_text": metrics_text, "output": output, "llm_seconds": seconds, "tokens": tokens})
            path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    asyncio.run(run_all())
    if missing_inputs:
        print("\nNot generated, transcript missing: " + "; ".join(missing_inputs))
    print(f"\n{len(results)} coach answers in {path.relative_to(ROOT)}")
    return 0


# ── facts: grounded and correct ─────────────────────────────────────

_NUM = r"(\d+(?:\.\d+)?)"
CLAIMS = {
    "pace": re.compile(_NUM + r"\s*(?:wpm|words per minute|words a minute)", re.I),
    "seconds": re.compile(_NUM + r"\s?-?(?:s|sec|secs|second|seconds)\b", re.I),
    "percent": re.compile(_NUM + r"\s*%"),
    "count": re.compile(r"\b(\d+)\s+(?:filler words?|fillers|filled pauses|ums?|uhs?|['\"]um['\"]s?|['\"]uh['\"]s?|"
                        r"long pauses|pauses|repeats|repetitions|repeated words|stutters|cut-?off words?|false starts)", re.I),
}
UNMEASURED = re.compile(_NUM + r"\s*(?:dB|decibels?|Hz|hertz|semitones?)\b", re.I)
STAMP = re.compile(r"\b(\d{1,2}):(\d{2})(?:\.\d)?\b")


def _output_text(output: dict) -> str:
    parts = []

    def walk(x):
        if isinstance(x, str):
            parts.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk({k: v for k, v in output.items() if k != "overall_score"})
    return "\n".join(parts)


def grounding(output: dict, metrics_text: str) -> dict:
    """Numbers the coach cites (with a unit) that are, or are not, present in the data it was given."""
    given = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", metrics_text)]
    given_stamps = [int(m) * 60 + int(s) for m, s in STAMP.findall(metrics_text)]
    text = _output_text(output)
    cited = ok = 0
    ungrounded = []
    for kind, rx in CLAIMS.items():
        for m in rx.finditer(text):
            v = float(m.group(1))
            cited += 1
            tol = 1.0 if kind == "pace" else 0.06 if kind == "seconds" else 0.0
            if any(abs(v - g) <= tol for g in given):
                ok += 1
            else:
                ungrounded.append(m.group(0))
    for m, s in STAMP.findall(text):
        cited += 1
        if any(abs(int(m) * 60 + int(s) - g) <= 2 for g in given_stamps):
            ok += 1
        else:
            ungrounded.append(f"{m}:{s}")
    unmeasured = [m.group(0) for m in UNMEASURED.finditer(text)]
    return {"cited": cited, "grounded": ok, "ungrounded": ungrounded, "unmeasured": unmeasured}


def reference_facts(group: str, audio: Path) -> dict:
    """Human (or audio-measured) facts to check each side's inputs against, where they exist."""
    if group == "ami":
        from app.services.prosody import decode_audio

        ref = json.loads((AMI / f"{audio.stem}.ref.json").read_text(encoding="utf-8"))
        toks = ref["tokens"]
        levels = coach_score.level_db(decode_audio(audio.read_bytes()))
        spoken = [t for t in toks if t["kind"] != "interruption" and t["end"] > t["start"]]
        silences = coach_score.acoustic_pauses(levels, coach_score.speech_level(levels, toks) - 12,
                                               (spoken[0]["start"], spoken[-1]["end"]))
        verbatim = " ".join(f"[{t['text'].upper()}]" if t["kind"] == "filler" else
                            (t["text"] + "-") if t["kind"] == "cutoff" else t["text"]
                            for t in toks if t["kind"] not in ("interruption",))
        return {"fillers": sum(t["kind"] == "filler" for t in toks),
                "repeated words": sum(t["kind"] == "repetition" for t in toks),
                "cut-off words": sum(t["kind"] == "cutoff" for t in toks),
                "long pauses (>= 0.7 s, from the audio)": len(silences),
                "pace (wpm over the speaking span)": coach_score.pace(toks, coach_score.REF_SPOKEN, ref["duration"])["wpm"],
                "duration_sec": ref["duration"],
                "human verbatim transcript": verbatim,
                "source": "AMI Meeting Corpus (human transcript; one speaker of a meeting, others may be faintly audible)"}
    truth = json.loads((OWN / "truth.json").read_text(encoding="utf-8")).get(audio.name, {})
    facts = {k.replace("_", " "): v for k, v in truth.items() if k != "emphasised"}
    if truth.get("emphasised"):
        facts["words the speaker meant to stress"] = truth["emphasised"]
    facts["source"] = ("the owner's practice recording" + ("; counts known by design" if facts else
                                                           "; no reference counts, judge by listening"))
    return facts


def cmd_facts(args) -> int:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    refs = {}
    rows = {}
    for r in results:
        g = grounding(r["output"], r["metrics_text"])
        key = (r["group"], r["side"])
        agg = rows.setdefault(key, {"cited": 0, "grounded": 0, "unmeasured": 0, "err": {}, "n": 0})
        agg["cited"] += g["cited"]
        agg["grounded"] += g["grounded"]
        agg["unmeasured"] += len(g["unmeasured"])
        agg["n"] += 1
        audio = (OWN if r["group"] == "own" else AMI) / r["clip"]
        ref = refs.setdefault(r["clip"], reference_facts(r["group"], audio))
        m = r["metrics"]
        # Today's metric also counts discourse words ("so", "like", "right") as fillers; the references count
        # um/uh only. Compare like with like: the um/uh-type part of each side's filler breakdown.
        umuh = sum(n for w, n in (m.get("filler_words") or {}).items() if w in FALLBACK_FILLERS)
        for name, mine, theirs in (("um/uh fillers", umuh if m.get("filler_words") is not None else None,
                                    ref.get("fillers")),
                                   ("long pauses", m.get("long_pauses"),
                                    ref.get("long pauses (>= 0.7 s, from the audio)", ref.get("long pauses"))),
                                   ("wpm", m.get("wpm"), ref.get("pace (wpm over the speaking span)"))):
            if mine is not None and theirs is not None:
                agg["err"].setdefault(name, []).append(abs(float(mine) - float(theirs)))
        if args.details and (g["ungrounded"] or g["unmeasured"]):
            print(f"  {r['group']} {r['clip']} {r['side']}: ungrounded {g['ungrounded']} unmeasured {g['unmeasured']}")

    def show(label, keys):
        for side in ("A", "B"):
            parts = [rows[k] for k in keys if k[1] == side and k in rows]
            if not parts:
                continue
            cited = sum(p["cited"] for p in parts)
            grounded = sum(p["grounded"] for p in parts)
            unmeasured = sum(p["unmeasured"] for p in parts)
            errs = {}
            for p in parts:
                for name, vals in p["err"].items():
                    errs.setdefault(name, []).extend(vals)
            err_txt = ", ".join(f"{n} {sum(v) / len(v):.1f}" for n, v in errs.items())
            print(f"  {label:9} {side} ({'today' if side == 'A' else 'new'}): {sum(p['n'] for p in parts)} answers, "
                  f"cited numbers grounded {grounded}/{cited}"
                  f"{f' ({grounded / cited:.0%})' if cited else ''}, unmeasured-quantity claims {unmeasured}; "
                  f"input error vs reference (mean abs): {err_txt or '-'}")
    print("Grounded = the number appears in the data that side was given. Input error = how far the measured\n"
          "facts given to the coach are from the human / audio reference.\n")
    show("own", [k for k in rows if k[0] == "own"])
    show("ami", [k for k in rows if k[0] == "ami"])
    show("combined", list(rows))
    return 0


# ── blind files ─────────────────────────────────────────────────────

def render_feedback(o: dict) -> str:
    """The analysis as the page shows it, as plain text."""
    lines = [f"Overall score: {o.get('overall_score')}", f"Summary: {o.get('summary')}"]
    if o.get("delivery_notes"):
        lines.append(f"Delivery notes: {o['delivery_notes']}")
    for key, title in (("vocabulary", "Vocabulary"), ("tone_and_emotion", "Tone & emotion"),
                       ("voice_modulation", "Voice modulation"), ("pacing_and_rhythm", "Pacing & rhythm"),
                       ("emphasis_and_delivery", "Emphasis & delivery"), ("clarity_and_structure", "Clarity & structure")):
        d = o.get(key) or {}
        lines.append(f"\n{title}: {d.get('score')}")
        for field, value in d.items():
            if field == "score" or value in (None, "", []):
                continue
            if isinstance(value, list):
                for v in value:
                    lines.append(f"  - {field}: {json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v}")
            else:
                lines.append(f"  - {field}: {value}")
    lines.append("\nTop 3 actions:")
    lines += [f"  {i}. {a}" for i, a in enumerate(o.get("top_3_actions") or [], 1)]
    return "\n".join(lines)


def _pairs():
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    by_clip = {}
    for r in results:
        by_clip.setdefault((r["group"], r["clip"]), {})[r["side"]] = r
    return {k: v for k, v in by_clip.items() if "A" in v and "B" in v}


def cmd_blind(args) -> int:
    pairs = _pairs()
    rng = random.Random(SEED + 1)
    refs = {clip: reference_facts(group, (OWN if group == "own" else AMI) / clip) for group, clip in pairs}
    # judge: every pair twice, sides swapped, shuffled
    judge_items, key = [], {}
    for (group, clip), sides in pairs.items():
        for flip in (False, True):
            first, second = ("B", "A") if flip else ("A", "B")
            judge_items.append({"group": group, "clip": clip, "first": first, "second": second})
    rng.shuffle(judge_items)
    pairs_json = []
    for n, it in enumerate(judge_items, 1):
        pid = f"p{n:03d}"
        key[pid] = it
        s = pairs[(it["group"], it["clip"])]
        pairs_json.append({"id": pid,
                           "recording": "the user's own practice recording" if it["group"] == "own"
                           else "an excerpt of one speaker in a real meeting",
                           "reference": refs[it["clip"]],
                           "A": render_feedback(s[it["first"]]["output"]),
                           "B": render_feedback(s[it["second"]]["output"])})
    (OUT / "pairs.json").write_text(json.dumps(pairs_json, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "pairs_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")

    # owner: every pair once, own random sides, one readable file per item
    owner = OUT / "owner"
    owner.mkdir(parents=True, exist_ok=True)
    items = list(pairs)
    rng.shuffle(items)
    okey = {}
    with open(owner / "answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "read this file", "listen to", "winner A/B/same", "note (optional)"])
        for n, (group, clip) in enumerate(items, 1):
            flip = rng.random() < 0.5
            first, second = ("B", "A") if flip else ("A", "B")
            okey[n] = {"group": group, "clip": clip, "first": first, "second": second}
            s = pairs[(group, clip)]
            audio = (OWN if group == "own" else AMI) / clip
            ref = {k: v for k, v in refs[clip].items() if k != "human verbatim transcript"}
            doc = [f"# Item {n}", "", f"Recording: `{audio.relative_to(ROOT)}`", "",
                   "Reference facts (human labels / measured from the audio):", "```",
                   json.dumps(ref, indent=1, ensure_ascii=False), "```", "",
                   "## Feedback A", "```", render_feedback(s[first]["output"]), "```", "",
                   "## Feedback B", "```", render_feedback(s[second]["output"]), "```"]
            (owner / f"item_{n:02d}.md").write_text("\n".join(doc), encoding="utf-8")
            w.writerow([n, f"item_{n:02d}.md", str(audio.relative_to(ROOT)), "", ""])
    (owner / "key.json").write_text(json.dumps(okey, indent=1), encoding="utf-8")
    print(f"Judge: {len(pairs_json)} pairs (each recording twice, sides swapped) -> {(OUT / 'pairs.json').relative_to(ROOT)}")
    print(f"Owner: {len(items)} items -> {owner.relative_to(ROOT)}\\ (do not open key.json until done)")
    return 0


# ── results ─────────────────────────────────────────────────────────

def cmd_results(args) -> int:
    key = json.loads((OUT / "pairs_key.json").read_text(encoding="utf-8"))
    verdicts_path = OUT / "judge_verdicts.json"
    judge = {}
    if verdicts_path.exists():
        for v in json.loads(verdicts_path.read_text(encoding="utf-8")):
            it = key[v["id"]]
            w = v["winner"]
            side = it["first"] if w == "A" else it["second"] if w == "B" else "same"
            judge.setdefault((it["group"], it["clip"]), []).append(side)
    owner = {}
    ans = OUT / "owner" / "answers.csv"
    if ans.exists():
        okey = json.loads((OUT / "owner" / "key.json").read_text(encoding="utf-8"))
        with open(ans, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        col = next(c for c in rows[0] if c.startswith("winner"))
        for r in rows:
            w = (r[col] or "").strip().upper()
            if w in ("A", "B", "SAME"):
                it = okey[str(int(r["item"]))]
                owner[(it["group"], it["clip"])] = it["first"] if w == "A" else it["second"] if w == "B" else "same"

    def judge_call(votes):
        """Both orders agree -> that side; disagree -> 'same' (position-dependent, so no preference)."""
        return votes[0] if len(set(votes)) == 1 else "same"

    names = {"A": "today (A)", "B": "new (B)", "same": "same"}
    for label, keep in (("own", {"own"}), ("ami", {"ami"}), ("combined", {"own", "ami"})):
        print(f"\n== {label} ==")
        for who, calls in (("judge", {k: judge_call(v) for k, v in judge.items()}), ("owner", owner)):
            sel = [v for k, v in calls.items() if k[0] in keep]
            if sel:
                print(f"  {who:6}: " + ", ".join(f"{names[s]} {sel.count(s)}" for s in ("B", "A", "same"))
                      + f"   (of {len(sel)})")
        if label == "combined" and judge:
            consistent = sum(1 for v in judge.values() if len(set(v)) == 1)
            print(f"  judge gave the same answer both ways round on {consistent}/{len(judge)} recordings")
        both = [k for k in owner if k in judge and k[0] in keep]
        if both:
            agree = sum(1 for k in both if owner[k] == judge_call(judge[k]))
            print(f"  owner and judge agree on {agree}/{len(both)}")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate")
    sub.add_parser("facts").add_argument("--details", action="store_true")
    sub.add_parser("blind")
    sub.add_parser("results")
    args = parser.parse_args()
    return {"generate": cmd_generate, "facts": cmd_facts, "blind": cmd_blind, "results": cmd_results}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
