"""
coach_latency.py — Does splitting a recording into parallel pieces cut the wait? (billed, small)
==================================================================================================
One 3-minute AMI clip, transcribed three ways with the LIVE key, in a rotating order:
  whole   the full clip as one FLAC request
  45 s    cut at quiet moments into ~45 s pieces, sent at the same time
  15 s    cut into ~15 s pieces, sent at the same time
For each: the wait (wall clock), each piece's time, and fillers / pauses found against AMI's human labels
and the audio-silence reference, so a faster setting that loses accuracy is visible.

    python -m evals.coach_latency               # prints the cost, sends nothing
    python -m evals.coach_latency --yes         # runs it (about 9 min of audio, ~$0.14)

Results are appended to evals/out/coach_latency/runs.json (git-ignored).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.services import speech_tokens, stt_nyra  # noqa: E402
from app.services.prosody import SAMPLE_RATE, decode_audio  # noqa: E402
from evals import coach_score  # noqa: E402

CLIP = ROOT / "evals" / "out" / "coach_data" / "ami" / "ami_ES2004a_B.wav"
OUT = ROOT / "evals" / "out" / "coach_latency"
SETTINGS = (("whole", 0), ("45 s", 45), ("15 s", 15))
USD_PER_SECOND = 0.90 / 3600


def accuracy(body: dict, ref: dict, levels, lvl: float) -> dict:
    tokens = speech_tokens.from_nyra(body)["tokens"]
    fillers = coach_score.match([(t["start"], t["end"]) for t in ref["tokens"] if t["kind"] == "filler"],
                                [(t["start"], t["end"]) for t in tokens if t["kind"] == "filler"])
    spoken = [t for t in ref["tokens"] if t["kind"] != "interruption" and t["end"] > t["start"]]
    span = (spoken[0]["start"], spoken[-1]["end"])
    silences = coach_score.acoustic_pauses(levels, lvl - 12, span)
    hyp = [p for p in coach_score.pauses(tokens) if p[1] > span[0] and p[0] < span[1]]
    pauses = coach_score.match(silences, hyp, same=coach_score._overlap_half)
    return {"fillers_found": fillers["tp"], "fillers_labelled": fillers["tp"] + fillers["fn"],
            "filler_extra": fillers["fp"], "pauses_found": pauses["tp"], "pauses_reference": pauses["tp"] + pauses["fn"]}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--yes", action="store_true", help="really send (billed)")
    args = parser.parse_args()

    data = CLIP.read_bytes()
    samples = decode_audio(data)
    seconds = len(samples) / SAMPLE_RATE
    cost = len(SETTINGS) * seconds * USD_PER_SECOND
    print(f"{CLIP.name}: {seconds:.0f} s of audio, sent {len(SETTINGS)} ways -> about ${cost:.2f}")
    if not args.yes:
        print("Nothing sent. Add --yes to run it with the live (billed) key.")
        return 0
    if not config.NYRA_API_KEY:
        print("No NYRA_API_KEY in .env.")
        return 1

    ref = json.loads(CLIP.with_suffix(".ref.json").read_text(encoding="utf-8"))
    levels = coach_score.level_db(samples)
    lvl = coach_score.speech_level(levels, ref["tokens"])
    flac_whole = stt_nyra._flac(samples, SAMPLE_RATE)
    OUT.mkdir(parents=True, exist_ok=True)
    runs_file = OUT / "runs.json"
    runs = json.loads(runs_file.read_text(encoding="utf-8")) if runs_file.exists() else []
    turn = len(runs) // len(SETTINGS)
    order = SETTINGS[turn % len(SETTINGS):] + SETTINGS[:turn % len(SETTINGS)]       # rotate between runs

    print(f"\n{'setting':7} {'pieces':>6} {'wait':>7}  {'each piece (s)':32} {'fillers':>8} {'pauses':>7}  cost")
    for name, piece in order:
        started = time.perf_counter()
        try:
            if piece:
                body = stt_nyra.transcribe_pieces(data, CLIP.name, "en", piece_sec=piece, api_key=config.NYRA_API_KEY)
            else:
                body = stt_nyra.transcribe(flac_whole, CLIP.stem + ".flac", "en", api_key=config.NYRA_API_KEY)
                body["_meta"]["pieces"] = 1
                body["_meta"]["piece_seconds"] = [body["_meta"]["seconds"]]
        except stt_nyra.NyraError as exc:
            print(f"{name:7} FAILED {exc.code}: {exc}")
            if exc.needs_top_up:
                return 1
            continue
        wait = time.perf_counter() - started
        meta = body.pop("_meta")
        acc = accuracy(body, ref, levels, lvl)
        each = ", ".join(f"{s:.1f}" for s in meta.get("piece_seconds") or [])
        print(f"{name:7} {meta['pieces']:>6} {wait:>6.1f}s  {each[:32]:32} "
              f"{acc['fillers_found']:>3}/{acc['fillers_labelled']:<4} {acc['pauses_found']:>3}/{acc['pauses_reference']:<3}"
              f"  ${float(meta.get('cost_usd') or 0):.4f}")
        runs.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "setting": name, "pieces": meta["pieces"],
                     "wait_sec": round(wait, 2), "piece_seconds": meta.get("piece_seconds"), **acc,
                     "cost_usd": meta.get("cost_usd")})
        runs_file.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print("\nfillers = found / labelled by humans (AMI); pauses = found / silences in the audio. One run is one sample:\n"
          "run it two or three times (the order rotates) before trusting a difference of a few seconds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
