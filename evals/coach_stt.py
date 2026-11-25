"""
coach_stt.py — Transcribe the Coach's test recordings once, then measure them for free
=========================================================================================
Transcription is billed ($0.90 per audio hour), everything after it is not. So
each recording is sent to Nyra ONCE and the response is cached; the timeline
step reads the cache and can be re-run as often as the timeline code changes.

    # 1. put recordings in evals/coach_clips/ (git-ignored), then:
    python -m evals.coach_stt transcribe              # free Test key: dummy transcripts, checks the wiring
    python -m evals.coach_stt transcribe --live       # prints the cost of the uncached clips, spends nothing
    python -m evals.coach_stt transcribe --live --yes # transcribes the uncached clips, billed
    # 2. offline, free, repeatable:
    python -m evals.coach_stt timeline --live

Optional ground truth, evals/coach_clips/truth.json, written by the person who
recorded the clips:

    {"pitch.webm": {"fillers": 6, "repetitions": 1, "long_pauses": 2, "emphasised": ["forty", "never"]}}

`timeline` then prints what was expected beside what was measured.

Outputs go to evals/out/coach_stt/<test|live>/ (git-ignored): <clip>.nyra.json
(the raw response, cached), <clip>.timeline.json and <clip>.timeline.txt.
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.services import prosody, speech_timeline, speech_tokens, stt_nyra  # noqa: E402

CLIPS = ROOT / "evals" / "coach_clips"
OUT = ROOT / "evals" / "out" / "coach_stt"
AUDIO = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".flac"}
USD_PER_SECOND = 0.90 / 3600


def clips(folder: Path) -> list:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in AUDIO)


def cmd_transcribe(args) -> int:
    mode = "live" if args.live else "test"
    key = config.NYRA_API_KEY if args.live else config.NYRA_API_KEY_TEST
    if not key:
        print(f"No {'NYRA_API_KEY' if args.live else 'NYRA_API_KEY_TEST'} in .env.")
        return 1
    out = OUT / mode
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in clips(args.clips) if not (out / f"{c.name}.nyra.json").exists()]
    cached = len(clips(args.clips)) - len(todo)
    if not todo:
        print(f"Nothing to do: {cached} clip(s) already cached in {out}.")
        return 0

    seconds = {c.name: len(prosody.decode_audio(c.read_bytes())) / prosody.SAMPLE_RATE for c in todo}
    billed = sum(math.ceil(s) for s in seconds.values())
    print(f"{len(todo)} clip(s) to transcribe ({cached} cached), {billed} s of audio.")
    if args.live:
        print(f"Estimated cost: ${billed * USD_PER_SECOND:.4f}")
        if not args.yes:
            print("Nothing sent. Add --yes to transcribe these clips with the live (billed) key.")
            return 0

    spent = 0.0
    for clip in todo:
        try:
            body = stt_nyra.transcribe(clip.read_bytes(), clip.name, args.language, api_key=key)
        except stt_nyra.NyraError as exc:
            print(f"  {clip.name}: FAILED {exc.code} — {exc}")
            if exc.needs_top_up:
                print("Stopping: the wallet needs a top-up.")
                return 1
            continue
        (out / f"{clip.name}.nyra.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
        meta = body.get("_meta", {})
        spent += float(meta.get("cost_usd") or 0)
        print(f"  {clip.name}: {seconds[clip.name]:.1f} s audio, {meta.get('seconds')} s request, "
              f"${meta.get('cost_usd')}, {meta.get('request_id')}")
    print(f"Done. Charged ${spent:.4f} (from Nyra's x-nyra-cost-usd headers).")
    return 0


def cmd_timeline(args) -> int:
    mode = "live" if args.live else "test"
    folder = OUT / mode
    truth_file = args.clips / "truth.json"
    truth = json.loads(truth_file.read_text(encoding="utf-8")) if truth_file.exists() else {}
    rows = []
    for clip in clips(args.clips):
        cache = folder / f"{clip.name}.nyra.json"
        if not cache.exists():
            print(f"  {clip.name}: not transcribed yet (run `transcribe{' --live' if args.live else ''}`)")
            continue
        parsed = speech_tokens.from_nyra(json.loads(cache.read_text(encoding="utf-8")))
        measured = prosody.measure_bytes(clip.read_bytes(), parsed["tokens"]) if parsed["tokens"] else None
        tl = speech_timeline.build(parsed["tokens"], measured, parsed["duration"])
        text = speech_timeline.render_text(tl) if parsed["tokens"] else ""
        (folder / f"{clip.name}.timeline.txt").write_text(text, encoding="utf-8")
        (folder / f"{clip.name}.timeline.json").write_text(json.dumps(
            {"typed_by": parsed["typed_by"], **tl}, indent=2), encoding="utf-8")
        m = tl["metrics"]
        emphasised = [e["text"] for e in tl["events"] if (e.get("prosody") or {}).get("emphasis")]
        rows.append((clip.name, m, emphasised, parsed["typed_by"], len(text)))
        if args.show:
            print(f"\n=== {clip.name} ===\n{text}")

    if not rows:
        return 1
    print(f"\n{'clip':28} {'fill':>4} {'rep':>4} {'pause':>5} {'emph':>4} {'typed':>8} {'~tokens':>7}")
    for name, m, emph, typed_by, chars in rows:
        print(f"{name[:28]:28} {m['filler_count']:>4} {m['repeated_words']:>4} {m['long_pauses']:>5} "
              f"{len(emph):>4} {typed_by:>8} {chars // 4:>7}")
        expected = truth.get(name)
        if expected:
            got = {"fillers": m["filler_count"], "repetitions": m["repeated_words"], "long_pauses": m["long_pauses"]}
            diffs = [f"{k} {got[k]} vs {expected[k]}" for k in got if k in expected]
            line = "    measured vs truth: " + ", ".join(diffs)
            if "emphasised" in expected:
                want = {speech_tokens.bare(w) for w in expected["emphasised"]}
                have = {speech_tokens.bare(w) for w in emph}
                line += f"; emphasis found {len(want & have)}/{len(want)}, extra {len(have - want)}"
            print(line)
    if mode == "test":
        print("\n(Test key: these are Nyra's dummy transcripts, not your speech. Use --live for real numbers.)")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # the Windows console defaults to cp1252 (no '→')
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("transcribe", "timeline"):
        p = sub.add_parser(name)
        p.add_argument("--clips", type=Path, default=CLIPS, help="folder with the recordings")
        p.add_argument("--live", action="store_true", help="the billed key and its cache (default: the free test key)")
    sub.choices["transcribe"].add_argument("--yes", action="store_true", help="really spend (with --live)")
    sub.choices["transcribe"].add_argument("--language", default="en")
    sub.choices["timeline"].add_argument("--show", action="store_true", help="print each rendered timeline")
    args = parser.parse_args()
    return cmd_transcribe(args) if args.command == "transcribe" else cmd_timeline(args)


if __name__ == "__main__":
    sys.exit(main())
