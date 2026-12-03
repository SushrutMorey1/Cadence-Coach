"""
coach_stt.py — Transcribe the Coach's test recordings once, then measure them for free
=========================================================================================
Two sources, so the switch from Whisper can be measured rather than claimed:

  • nyra     CrisperWhisper 2.0 (Nyra's API): verbatim, typed disfluencies. Billed
             ($0.90 per audio hour) with --live; the free Test key gives dummy transcripts.
  • whisper  Groq Whisper with the app's own model and filler prompt, plus word
             timestamps. Free, but needs GROQ_API_KEY set for this command (the second
             account's key; the key in .env is deliberately not used, as in the other evals).

Each recording is transcribed ONCE per source and cached; everything after that
(tokens, loudness and pitch, timeline, comparison) runs offline and costs nothing.

    # put recordings in evals/coach_clips/ (git-ignored), then:
    python -m evals.coach_stt transcribe                      # Nyra Test key: free, checks the wiring
    python -m evals.coach_stt transcribe --live               # prints the cost, spends nothing
    python -m evals.coach_stt transcribe --live --yes         # Nyra, billed
    GROQ_API_KEY=... python -m evals.coach_stt transcribe --source whisper
    # offline, free, repeatable:
    python -m evals.coach_stt timeline --live --show          # (or --source whisper)
    python -m evals.coach_stt compare                         # Nyra live vs Whisper vs truth.json

Ground truth, evals/coach_clips/truth.json (counts of um/uh-type fillers only):

    {"3_planted.m4a": {"fillers": 5, "repetitions": 2, "long_pauses": 0, "emphasised": []}}

Outputs go to evals/out/coach_stt/<nyra-test|nyra-live|whisper>/ (git-ignored).
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

_GROQ_KEY_FROM_ENV = os.environ.get("GROQ_API_KEY")      # read before app.config loads .env

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.services import prosody, speech_timeline, speech_tokens, stt_nyra  # noqa: E402

CLIPS = ROOT / "evals" / "coach_clips"
OUT = ROOT / "evals" / "out" / "coach_stt"
AUDIO = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".flac"}
USD_PER_SECOND = 0.90 / 3600
WHISPER_SPACING_SEC = 3.2


def clips(folder: Path) -> list:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in AUDIO)


def source_name(args) -> str:
    if args.source == "whisper":
        return "whisper"
    base = "nyra-live" if args.live else "nyra-test"
    piece = getattr(args, "pieces", 0) or 0
    return f"{base}-pieces{int(piece)}" if piece > 0 else base


def cache_path(source: str, clip: Path) -> Path:
    return OUT / source / f"{clip.name}.{source.split('-')[0]}.json"


# ── transcription (the only step that calls out) ────────────────────

def _whisper(clip: Path, language: str, client) -> dict:
    from app.services.stt import _WHISPER_FILLER_PRIME
    started = time.perf_counter()
    result = client.audio.transcriptions.create(
        model=config.WHISPER_MODEL, file=(clip.name, clip.read_bytes()), language=language,
        prompt=_WHISPER_FILLER_PRIME, response_format="verbose_json", timestamp_granularities=["word", "segment"],
    )
    body = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    if not body.get("words") and (body.get("text") or "").strip():
        raise RuntimeError("Whisper returned no word timestamps")
    body["_meta"] = {"seconds": round(time.perf_counter() - started, 3), "model": config.WHISPER_MODEL}
    return body


def cmd_transcribe(args) -> int:
    source = source_name(args)
    all_clips = clips(args.clips)
    todo = [c for c in all_clips if not cache_path(source, c).exists()]
    if not todo:
        print(f"Nothing to do: {len(all_clips)} clip(s) already cached for {source}.")
        return 0
    (OUT / source).mkdir(parents=True, exist_ok=True)
    seconds = {c.name: len(prosody.decode_audio(c.read_bytes())) / prosody.SAMPLE_RATE for c in todo}
    billed = sum(math.ceil(s) for s in seconds.values())
    print(f"{source}: {len(todo)} clip(s) to transcribe ({len(all_clips) - len(todo)} cached), {billed} s of audio.")

    if source == "whisper":
        if not _GROQ_KEY_FROM_ENV:
            print("GROQ_API_KEY is not set for this command; the key in .env is deliberately not used.")
            return 1
        from groq import Groq, RateLimitError
        client = Groq(api_key=_GROQ_KEY_FROM_ENV, max_retries=0)

        def call(c):
            # Groq's free tier allows about 20 transcriptions a minute: space requests out, and on a 429
            # wait as long as Groq says (visible, never silent), at most three times per clip.
            for attempt in range(4):
                time.sleep(WHISPER_SPACING_SEC)
                try:
                    return _whisper(c, args.language, client)
                except RateLimitError as exc:
                    wait = float(getattr(exc, "response", None) and exc.response.headers.get("retry-after") or 20)
                    print(f"  {c.name}: Groq rate limit, waiting {wait:.0f} s ({attempt + 1}/3)")
                    if attempt == 3:
                        raise
                    time.sleep(wait)
    else:
        key = config.NYRA_API_KEY if args.live else config.NYRA_API_KEY_TEST
        if not key:
            print(f"No {'NYRA_API_KEY' if args.live else 'NYRA_API_KEY_TEST'} in .env.")
            return 1
        if args.live:
            print(f"Estimated cost: ${billed * USD_PER_SECOND:.4f}")
            if not args.yes:
                print("Nothing sent. Add --yes to transcribe these clips with the live (billed) key.")
                return 0
        if args.pieces:
            call = lambda c: stt_nyra.transcribe_pieces(c.read_bytes(), c.name, args.language,  # noqa: E731
                                                        piece_sec=args.pieces, api_key=key)
        else:
            call = lambda c: stt_nyra.transcribe(c.read_bytes(), c.name, args.language, api_key=key)  # noqa: E731

    spent = 0.0
    for clip in todo:
        try:
            body = call(clip)
        except stt_nyra.NyraError as exc:
            print(f"  {clip.name}: FAILED {exc.code}: {exc}")
            if exc.needs_top_up:
                print("Stopping: the wallet needs a top-up.")
                return 1
            continue
        except Exception as exc:
            # Groq's SDK hides the reason in the response body; print it (it never contains the key).
            detail = getattr(exc, "body", None) or getattr(getattr(exc, "response", None), "text", "")
            print(f"  {clip.name}: FAILED {type(exc).__name__}: {exc}" + (f"\n    details: {str(detail)[:400]}" if detail else ""))
            continue
        cache_path(source, clip).write_text(json.dumps(body, indent=2), encoding="utf-8")
        meta = body.get("_meta", {})
        spent += float(meta.get("cost_usd") or 0)
        print(f"  {clip.name}: {seconds[clip.name]:.1f} s audio, {meta.get('seconds')} s request"
              + (f", ${meta.get('cost_usd')}, {meta.get('request_id')}" if source != "whisper" else ""))
    if source != "whisper":
        print(f"Done. Charged ${spent:.4f} (from Nyra's x-nyra-cost-usd headers).")
    return 0


# ── offline steps ───────────────────────────────────────────────────

def analyse(source: str, clip: Path):
    """Cached transcript + audio → (parsed, timeline, emphasised words), or None if not cached."""
    cache = cache_path(source, clip)
    if not cache.exists():
        return None
    body = json.loads(cache.read_text(encoding="utf-8"))
    parsed = speech_tokens.from_whisper(body) if source == "whisper" else speech_tokens.from_nyra(body)
    measured = prosody.measure_bytes(clip.read_bytes(), parsed["tokens"]) if parsed["tokens"] else None
    tl = speech_timeline.build(parsed["tokens"], measured, parsed["duration"])
    emphasised = [e["text"] for e in tl["events"] if (e.get("prosody") or {}).get("emphasis")]
    return parsed, tl, emphasised, body.get("_meta", {})


def cmd_timeline(args) -> int:
    source = source_name(args)
    print(f"\n{'clip':28} {'fill':>4} {'rep':>4} {'pause':>5} {'emph':>4} {'typed':>8} {'~tokens':>7}")
    found = False
    for clip in clips(args.clips):
        result = analyse(source, clip)
        if result is None:
            print(f"{clip.name[:28]:28} not transcribed for {source} yet")
            continue
        found = True
        parsed, tl, emphasised, _ = result
        text = speech_timeline.render_text(tl) if parsed["tokens"] else ""
        (OUT / source / f"{clip.name}.timeline.txt").write_text(text, encoding="utf-8")
        (OUT / source / f"{clip.name}.timeline.json").write_text(
            json.dumps({"typed_by": parsed["typed_by"], **tl}, indent=2), encoding="utf-8")
        m = tl["metrics"]
        print(f"{clip.name[:28]:28} {m['filler_count']:>4} {m['repeated_words']:>4} {m['long_pauses']:>5} "
              f"{len(emphasised):>4} {parsed['typed_by']:>8} {len(text) // 4:>7}")
        if args.show:
            print(f"\n=== {clip.name} ===\n{text}\n")
    if source == "nyra-test":
        print("\n(Test key: Nyra's dummy transcripts, not your speech. Use --live for real numbers.)")
    return 0 if found else 1


def cmd_compare(args) -> int:
    truth_file = args.clips / "truth.json"
    truth = json.loads(truth_file.read_text(encoding="utf-8")) if truth_file.exists() else {}
    sources = ("nyra-live", "whisper")
    totals = {s: {"fillers": 0, "repetitions": 0, "long_pauses": 0, "emph_hit": 0, "emph_extra": 0, "secs": []}
              for s in sources}
    want_totals = {"fillers": 0, "repetitions": 0, "long_pauses": 0, "emphasised": 0}
    print(f"{'clip':24} {'source':10} {'fillers':>8} {'repeats':>8} {'pauses':>7} {'emphasis':>12} {'request':>8}")
    for clip in clips(args.clips):
        expected = truth.get(clip.name, {})
        want = {speech_tokens.bare(w) for w in expected.get("emphasised", [])}
        for k in ("fillers", "repetitions", "long_pauses"):
            want_totals[k] += expected.get(k, 0)
        want_totals["emphasised"] += len(want)
        for source in sources:
            result = analyse(source, clip)
            if result is None:
                print(f"{clip.name[:24]:24} {source:10} not transcribed")
                continue
            _, tl, emphasised, meta = result
            m = tl["metrics"]
            have = {speech_tokens.bare(w) for w in emphasised}
            got = {"fillers": m["filler_count"], "repetitions": m["repeated_words"], "long_pauses": m["long_pauses"]}
            t = totals[source]
            for k in got:
                t[k] += got[k]
            t["emph_hit"] += len(want & have)
            t["emph_extra"] += len(have - want)
            if meta.get("seconds") is not None:
                t["secs"].append(float(meta["seconds"]))

            def cell(k):
                return f"{got[k]}/{expected[k]}" if k in expected else str(got[k])
            emph = f"{len(want & have)}/{len(want)} +{len(have - want)}" if "emphasised" in expected else str(len(have))
            print(f"{clip.name[:24]:24} {source:10} {cell('fillers'):>8} {cell('repetitions'):>8} "
                  f"{cell('long_pauses'):>7} {emph:>12} {meta.get('seconds', '-'):>8}")
    print("\nTotals (found/expected; emphasis = hits/expected +extra; request = median seconds):")
    for source in sources:
        t = totals[source]
        secs = sorted(t["secs"])
        median = secs[len(secs) // 2] if secs else "-"
        print(f"  {source:10} fillers {t['fillers']}/{want_totals['fillers']}, repeats {t['repetitions']}/"
              f"{want_totals['repetitions']}, long pauses {t['long_pauses']}/{want_totals['long_pauses']}, "
              f"emphasis {t['emph_hit']}/{want_totals['emphasised']} +{t['emph_extra']}, request {median}")
    print("\nCounts are totals per clip, not matched by position: a missed filler and an invented one cancel out.\n"
          "Read the timelines (timeline --show) for the clips where the numbers disagree.")
    return 0


def cmd_check_groq(args) -> int:
    """Diagnose the Groq key set for this command without ever printing it."""
    import io
    import wave
    import httpx

    key = _GROQ_KEY_FROM_ENV or ""
    print(f"key: set={bool(key)} length={len(key)} starts_with_gsk_={key.startswith('gsk_')} "
          f"has_whitespace={any(c.isspace() for c in key)} plain_ascii={key.isascii() and key.isprintable()}")
    if not key:
        return 1
    headers = {"Authorization": f"Bearer {key.strip()}"}
    r = httpx.get("https://api.groq.com/openai/v1/models", headers=headers, timeout=30)
    whisper = sorted(m["id"] for m in r.json().get("data", []) if "whisper" in m["id"]) if r.status_code == 200 else []
    print(f"models list: HTTP {r.status_code}; whisper models on this account: {whisper or r.text[:200]}")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 32000)                 # 2 s of silence
    for label, extra in (("plain json", {"response_format": "json"}),
                         ("word timestamps", {"response_format": "verbose_json", "timestamp_granularities[]": ["word", "segment"]})):
        r = httpx.post("https://api.groq.com/openai/v1/audio/transcriptions", headers=headers, timeout=60,
                       data={"model": config.WHISPER_MODEL, "language": "en", **extra},
                       files={"file": ("check.wav", buf.getvalue(), "audio/wav")})
        print(f"transcription ({label}): HTTP {r.status_code} {r.text[:300]!r}")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # the Windows console defaults to cp1252 (no '→')
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-groq", help="diagnose the GROQ_API_KEY set for this command (never prints it)")
    for name in ("transcribe", "timeline", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--clips", type=Path, default=CLIPS, help="folder with the recordings")
        if name != "compare":
            p.add_argument("--source", choices=("nyra", "whisper"), default="nyra")
            p.add_argument("--live", action="store_true", help="Nyra's billed key and its cache (default: test key)")
            p.add_argument("--pieces", type=float, default=0,
                           help="Nyra only: cut at quiet moments into pieces of about this many seconds, sent in parallel")
    sub.choices["transcribe"].add_argument("--yes", action="store_true", help="really spend (Nyra with --live)")
    sub.choices["transcribe"].add_argument("--language", default="en")
    sub.choices["timeline"].add_argument("--show", action="store_true", help="print each rendered timeline")
    args = parser.parse_args()
    return {"transcribe": cmd_transcribe, "timeline": cmd_timeline, "compare": cmd_compare,
            "check-groq": cmd_check_groq}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
