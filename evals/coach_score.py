"""
coach_score.py — Score the Coach's measurements against human references
==========================================================================
Reads the cached transcripts written by evals/coach_stt.py (no API calls, free)
and the references fetched by evals/coach_data.py.

    python -m evals.coach_score score --source whisper        # AMI: fillers, repeats, cut-offs, pauses, pace
    python -m evals.coach_score emphasis --source whisper     # StressTest: learn on train half, grade on test half
    python -m evals.coach_score label-emphasis                # add the graded emphasis label to the AMI clips

Scoring is position-matched, not counted: a detected filler counts only if it
sits where a labelled filler is (the intervals overlap, or their centres are
within MATCH_TOL_SEC), each label matched at most once. So a missed filler and
an invented one no longer cancel out.

Emphasis: the detector's rule is chosen on StressTest's TRAIN half and its
accuracy is reported on the TEST half it never saw. That test score is the
reliability of the emphasis label later added to AMI; the AMI labels are never
used to grade the detector (it would be grading itself).
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services import prosody, speech_tokens  # noqa: E402
from app.services.speech_timeline import LONG_PAUSE_SEC  # noqa: E402
from evals import coach_stt  # noqa: E402

DATA = ROOT / "evals" / "out" / "coach_data"
PARAMS_FILE = DATA / "emphasis_params.json"
MATCH_TOL_SEC = 0.5
PACE_WINDOW_SEC = 30.0
REF_SPOKEN = ("word", "repetition", "cutoff")          # AMI kinds that count as words for pace
CATEGORIES = ("filler", "repetition", "cutoff")
F1_TOLERANCE = 0.03          # emphasis: take the strictest rule within this much of the best train F1


# ── matching ────────────────────────────────────────────────────────

def _centre(iv):
    return (iv[0] + iv[1]) / 2


def _near(a, b, tol=MATCH_TOL_SEC):
    return min(a[1], b[1]) > max(a[0], b[0]) or abs(_centre(a) - _centre(b)) <= tol


def _overlap_half(a, b):
    """Pauses match when they overlap by at least half of the shorter one."""
    shared = min(a[1], b[1]) - max(a[0], b[0])
    return shared > 0 and shared >= 0.5 * min(a[1] - a[0], b[1] - b[0])


def match(ref: list, hyp: list, same=_near) -> dict:
    """One-to-one matching of (start, end) intervals, closest centres first."""
    pairs = sorted((abs(_centre(r) - _centre(h)), i, j)
                   for i, r in enumerate(ref) for j, h in enumerate(hyp) if same(r, h))
    used_r, used_h = set(), set()
    for _, i, j in pairs:
        if i not in used_r and j not in used_h:
            used_r.add(i)
            used_h.add(j)
    return {"tp": len(used_r), "fp": len(hyp) - len(used_h), "fn": len(ref) - len(used_r),
            "missed": [ref[i] for i in range(len(ref)) if i not in used_r],
            "extra": [hyp[j] for j in range(len(hyp)) if j not in used_h]}


def prf(tp: int, fp: int, fn: int) -> tuple:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return p, r, f


def pauses(tokens: list, min_gap: float = LONG_PAUSE_SEC) -> list:
    """Silent gaps of at least `min_gap` between consecutive sounds (zero-length markers ignored)."""
    timed = sorted((t for t in tokens if t["end"] > t["start"]), key=lambda t: t["start"])
    out, last_end = [], None
    for t in timed:
        if last_end is not None and t["start"] - last_end >= min_gap:
            out.append((last_end, t["start"]))
        last_end = t["end"] if last_end is None else max(last_end, t["end"])
    return out


def pace(tokens: list, spoken_kinds, duration: float) -> dict:
    """Words per minute over the speaking span, and per PACE_WINDOW_SEC window (words by start time)."""
    words = [t for t in tokens if t["kind"] in spoken_kinds]
    if len(words) < 2:
        return {"wpm": None, "windows": []}
    span = words[-1]["end"] - words[0]["start"]
    n = int(duration // PACE_WINDOW_SEC) or 1
    counts = [0] * n
    for w in words:
        k = int(w["start"] // PACE_WINDOW_SEC)
        if k < n:
            counts[k] += 1
    return {"wpm": round(len(words) / span * 60, 1) if span > 0 else None,
            "windows": [c * 60 / PACE_WINDOW_SEC for c in counts]}


# ── AMI: disfluencies, pauses, pace ─────────────────────────────────

def score_clip(ref: dict, hyp_tokens: list) -> dict:
    result = {}
    for kind in CATEGORIES:
        r = [(t["start"], t["end"]) for t in ref["tokens"] if t["kind"] == kind]
        h = [(t["start"], t["end"]) for t in hyp_tokens if t["kind"] == kind]
        result[kind] = match(r, h)
    result["pause"] = match(pauses(ref["tokens"]), pauses(hyp_tokens), same=_overlap_half)
    rp = pace(ref["tokens"], REF_SPOKEN, ref["duration"])
    hp = pace(hyp_tokens, speech_tokens.SPOKEN_KINDS, ref["duration"])
    pairs = [(a, b) for a, b in zip(rp["windows"], hp["windows"]) if a >= 10]   # windows with real speech
    result["pace"] = {"ref_wpm": rp["wpm"], "hyp_wpm": hp["wpm"],
                      "window_mae": round(sum(abs(a - b) for a, b in pairs) / len(pairs), 1) if pairs else None}
    return result


def cmd_score(args) -> int:
    folder = DATA / "ami"
    refs = sorted(folder.glob("*.ref.json"))
    if not refs:
        print("No AMI references: run `python -m evals.coach_data fetch` first.")
        return 1
    totals = {k: {"tp": 0, "fp": 0, "fn": 0} for k in (*CATEGORIES, "pause")}
    print(f"source: {args.source}   (P/R/F1 position-matched; pace = words per minute)\n")
    print(f"{'clip':18} {'fillers':>16} {'repeats':>16} {'cut-offs':>16} {'pauses':>16} {'wpm ref/hyp':>12} {'win MAE':>8}")
    scored = 0
    for ref_path in refs:
        clip = folder / (ref_path.name[: -len(".ref.json")] + ".wav")
        result = coach_stt.analyse(args.source, clip)
        if result is None:
            print(f"{clip.stem:18} not transcribed for {args.source}")
            continue
        scored += 1
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        s = score_clip(ref, result[0]["tokens"])
        cells = []
        for k in (*CATEGORIES, "pause"):
            for f in ("tp", "fp", "fn"):
                totals[k][f] += s[k][f]
            cells.append(f"{s[k]['tp']}/{s[k]['tp'] + s[k]['fn']} +{s[k]['fp']}")
        pc = s["pace"]
        print(f"{clip.stem:18} " + " ".join(f"{c:>16}" for c in cells)
              + f" {pc['ref_wpm']}/{pc['hyp_wpm']:>5} {pc['window_mae']!s:>8}")
        if args.details:
            for k in (*CATEGORIES, "pause"):
                if s[k]["missed"] or s[k]["extra"]:
                    print(f"    {k}: missed at {[round(m[0], 1) for m in s[k]['missed']]}, "
                          f"extra at {[round(e[0], 1) for e in s[k]['extra']]}")
    if not scored:
        return 1
    print("\nCell = found/labelled +extra.  Totals:")
    for k, t in totals.items():
        p, r, f = prf(t["tp"], t["fp"], t["fn"])
        fmt = lambda v: "  -  " if v is None else f"{v:.2f}"   # noqa: E731
        print(f"  {k:10} precision {fmt(p)}  recall {fmt(r)}  F1 {fmt(f)}   "
              f"(labelled {t['tp'] + t['fn']}, found {t['tp']}, extra {t['fp']})")
    print("\nAMI's reference covers this speaker only; words from other speakers picked up by the headset\n"
          "(crosstalk) can show as extras and can fill reference pauses. Use --details to list them.")
    return 0


# ── pauses from the audio itself ────────────────────────────────────
# AMI's aligner stretches words across real silences (checked 26 Nov: 36 of 39 "extra" pauses in one clip
# were quiet audio inside an AMI word), so AMI's word gaps miss pauses. This reference comes from the audio:
# a pause is >= LONG_PAUSE_SEC where the level stays DROP_DB below the speaker's speech level.

FRAME_SEC, WIN_SEC = 0.01, 0.025
BLIP_SEC = 0.05                     # louder runs shorter than this do not break a silence (clicks, breath onsets)
DROP_CANDIDATES = tuple(range(8, 41, 2))
AMI_PAUSE_RECALL = 0.95


def level_db(samples, sr: int = 16_000):
    """Frame levels in dB, one per FRAME_SEC (RMS over WIN_SEC)."""
    import numpy as np

    hop, win = int(FRAME_SEC * sr), int(WIN_SEC * sr)
    n = max(0, (len(samples) - win) // hop + 1)
    if not n:
        return np.zeros(0)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(samples[idx].astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-7))


def speech_level(levels, tokens) -> float:
    """Median frame level inside the reference words: the speaker's own speaking level."""
    import numpy as np

    vals = [levels[int(t["start"] / FRAME_SEC): int(t["end"] / FRAME_SEC)] for t in tokens
            if t["kind"] in ("word", "repetition", "filler") and t["end"] > t["start"]]
    vals = [v for v in vals if len(v)]
    return float(np.median(np.concatenate(vals))) if vals else float("nan")


def acoustic_pauses(levels, threshold_db: float, span: tuple, min_len: float = LONG_PAUSE_SEC) -> list:
    """Silences >= min_len (level below threshold, blips under BLIP_SEC ignored) inside span = (first word start, last word end)."""
    quiet = [lv < threshold_db for lv in levels]
    # fill short loud blips inside quiet stretches
    blip = int(BLIP_SEC / FRAME_SEC)
    i = 0
    while i < len(quiet):
        if not quiet[i]:
            j = i
            while j < len(quiet) and not quiet[j]:
                j += 1
            if j - i < blip and i > 0 and j < len(quiet):
                for k in range(i, j):
                    quiet[k] = True
            i = j
        else:
            i += 1
    out, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            start, end = i * FRAME_SEC + WIN_SEC / 2, j * FRAME_SEC + WIN_SEC / 2
            start, end = max(start, span[0]), min(end, span[1])
            if end - start >= min_len:
                out.append((round(start, 2), round(end, 2)))
            i = j
        else:
            i += 1
    return out


def cmd_pauses(args) -> int:
    """Build the audio-based pause reference, check it recovers AMI's own pauses, then score both models."""
    from app.services.prosody import decode_audio

    folder = DATA / "ami"
    clips = []
    for ref_path in sorted(folder.glob("*.ref.json")):
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        audio = folder / (ref_path.name[: -len(".ref.json")] + ".wav")
        levels = level_db(decode_audio(audio.read_bytes()))
        spoken = [t for t in ref["tokens"] if t["kind"] not in ("interruption",) and t["end"] > t["start"]]
        span = (spoken[0]["start"], spoken[-1]["end"])
        clips.append((audio, ref, levels, speech_level(levels, ref["tokens"]), span))

    # 1. the margin: strictest drop that still recovers >= AMI_PAUSE_RECALL of AMI's labelled pauses
    print("Margin below the speaker's speech level -> share of AMI's labelled pauses recovered, silences found:")
    chosen = None
    for drop in DROP_CANDIDATES:
        tp = labelled = found = 0
        for _, ref, levels, lvl, span in clips:
            ami = pauses(ref["tokens"])
            mine = acoustic_pauses(levels, lvl - drop, span)
            m = match(ami, mine, same=_overlap_half)
            tp, labelled, found = tp + m["tp"], labelled + len(ami), found + len(mine)
        recall = tp / labelled if labelled else 0
        print(f"  {drop:>2} dB: {recall:.0%} of {labelled} AMI pauses, {found} silences")
        if recall >= AMI_PAUSE_RECALL:
            chosen = drop
    if chosen is None:
        print(f"No margin recovers {AMI_PAUSE_RECALL:.0%} of AMI's pauses; check the audio.")
        return 1
    print(f"\nChosen: {chosen} dB below the speaker's level (the strictest that recovers "
          f">= {AMI_PAUSE_RECALL:.0%} of AMI's pauses; fixed before scoring any model).\n")

    # 2. score the models against it
    print(f"{'source':10} {'clip':18} {'reference':>9} {'found':>6} {'extra':>6}")
    pieces = sorted(p.name for p in coach_stt.OUT.glob("nyra-live-pieces*") if p.is_dir())
    for source in ("whisper", "nyra-live", *pieces):
        tot = {"tp": 0, "fp": 0, "fn": 0}
        for audio, ref, levels, lvl, span in clips:
            result = coach_stt.analyse(source, audio)
            if result is None:
                continue
            reference = acoustic_pauses(levels, lvl - chosen, span)
            hyp = [p for p in pauses(result[0]["tokens"]) if p[1] > span[0] and p[0] < span[1]]
            m = match(reference, hyp, same=_overlap_half)
            for k in tot:
                tot[k] += m[k]
            print(f"{source:10} {audio.stem:18} {len(reference):>9} {m['tp']:>6} {m['fp']:>6}")
        p, r, f = prf(tot["tp"], tot["fp"], tot["fn"])
        fmt = lambda v: "  -  " if v is None else f"{v:.2f}"   # noqa: E731
        print(f"{source:10} {'TOTAL':18} precision {fmt(p)}  recall {fmt(r)}  F1 {fmt(f)}   "
              f"(reference {tot['tp'] + tot['fn']}, found {tot['tp']}, extra {tot['fp']})\n")
    print("A pause = at least 0.7 s quieter than the threshold. Other speakers heard on the headset can fill\n"
          "a silence, so the reference may miss a few real pauses; it does not invent them.")
    return 0


# ── StressTest: emphasis ────────────────────────────────────────────

def emphasis_samples(source: str) -> list:
    """One row per reference word that the transcript matched: label, split and the prosody evidence."""
    folder = DATA / "stresstest"
    rows = []
    for ref_path in sorted(folder.glob("*.ref.json")):
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        clip = next((p for p in folder.glob(ref_path.name[: -len(".ref.json")] + ".*")
                     if p.suffix.lower() in coach_stt.AUDIO), None)
        result = clip and coach_stt.analyse(source, clip)
        if not result:
            continue
        _, tl, _, _ = result
        hyp = [e for e in tl["events"] if e["type"] != "pause"]
        ref_words = ref["text"].split()
        labels = ref["binary"] if len(ref["binary"]) == len(ref_words) else \
            [1 if i in set(ref["stressed_indices"]) else 0 for i in range(len(ref_words))]
        sm = difflib.SequenceMatcher(a=[speech_tokens.bare(w) for w in ref_words],
                                     b=[speech_tokens.bare(e["text"]) for e in hyp], autojunk=False)
        for block in sm.get_matching_blocks():
            for k in range(block.size):
                e = hyp[block.b + k]
                p = e.get("prosody")
                if not p or not p.get("z"):
                    continue
                rows.append({"clip": clip.name, "text_id": ref["transcription_id"], "split": ref["split"],
                             "label": labels[block.a + k], "z": p["z"], "loud_db": p["loud_db"],
                             "current_rule": p["emphasis"], "word": e["text"]})
    return rows


def rule_score(z: dict, params: dict) -> float:
    return sum(params[w] * max(0.0, z.get(cue) or 0.0) for cue, w in (("loud", "w_loud"), ("pitch", "w_pitch"),
                                                                        ("long", "w_long")))


def predict(row: dict, params: dict) -> bool:
    """Is this word stressed? 'weighted' rules add the cues; 'both' rules need longer AND louder."""
    if params.get("type") == "both":
        return _is_long(row, params) and (row["z"].get("loud") or -9) >= params["loud_z"] \
            and (row["loud_db"] is None or row["loud_db"] >= params["min_loud_db"])
    return rule_score(row["z"], params) >= params["threshold"] and (row["loud_db"] is None or row["loud_db"] >= params["min_loud_db"])


def _is_long(row: dict, params: dict) -> bool:
    return (row["z"].get("long") or -9) >= params["long_z"]


def stretched(row: dict, params: dict) -> bool:
    """Drawn out but not louder: the listening check heard these as thinking, not stress ('both' rules only)."""
    return params.get("type") == "both" and _is_long(row, params) and not predict(row, params)


def _f1_of(rows, decide):
    tp = sum(1 for r in rows if decide(r) and r["label"])
    fp = sum(1 for r in rows if decide(r) and not r["label"])
    fn = sum(1 for r in rows if not decide(r) and r["label"])
    return prf(tp, fp, fn), (tp, fp, fn)


def cmd_emphasis(args) -> int:
    rows = emphasis_samples(args.source)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not test:
        print(f"Not enough transcribed StressTest clips for {args.source}: run coach_stt transcribe "
              f"--clips evals/out/coach_data/stresstest first.")
        return 1
    print(f"source: {args.source}; matched words: train {len(train)}, test {len(test)} "
          f"(stressed: {sum(r['label'] for r in train)} / {sum(r['label'] for r in test)})\n")

    print("What separates stressed words (train half): mean robust z against the speaker's other words")
    for cue in ("loud", "pitch", "long"):
        on = [r["z"][cue] for r in train if r["label"] and r["z"].get(cue) is not None]
        off = [r["z"][cue] for r in train if not r["label"] and r["z"].get(cue) is not None]
        print(f"  {cue:6} stressed {sum(on) / len(on):+.2f}   unstressed {sum(off) / len(off):+.2f}")

    def best_of(candidates, strictness=None):
        """Best train F1; with `strictness`, the strictest rule within F1_TOLERANCE of the best (fixed before
        the second listening batch: on read speech F1 is flat across thresholds, and the most lenient
        corner flagged ~41% of meeting words as stressed or stretched)."""
        scored = []
        for params in candidates:
            (_, _, f), _ = _f1_of(train, lambda r: predict(r, params))
            if f is not None:
                scored.append((f, params))
        top = max(f for f, _ in scored)
        if strictness is None:
            return next(p for f, p in scored if f == top)
        return max((p for f, p in scored if f >= top - F1_TOLERANCE), key=strictness)

    grid = [0.0, 0.5, 1.0]
    weighted = best_of({"type": "weighted", "w_loud": wl, "w_pitch": wp, "w_long": wd, "threshold": thr,
                        "min_loud_db": ml}
                       for wl in grid for wp in grid for wd in grid if wl or wp or wd
                       for thr in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0) for ml in (-99.0, 0.0))
    # Longer AND louder: the blind listening check on AMI (26 Nov) heard long-but-not-louder words as
    # thinking aloud, not stress. Loudness is required here; the long-only words become "stretched".
    both = best_of(({"type": "both", "long_z": lz, "loud_z": dz, "min_loud_db": ml}
                    for lz in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
                    for dz in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5) for ml in (-99.0, 0.0, 2.0, 3.0)),
                   strictness=lambda p: (p["long_z"], p["loud_z"], p["min_loud_db"]))
    params = both
    report = {}
    for name, decide in (("chosen rule: longer AND louder", lambda r: predict(r, both)),
                         ("weighted rule (yesterday)", lambda r: predict(r, weighted)),
                         ("current rule (app today)", lambda r: r["current_rule"])):
        (p, r, f), counts = _f1_of(test, decide)
        (_, _, ftr), _ = _f1_of(train, decide)
        report[name] = {"test_precision": p, "test_recall": r, "test_f1": f, "train_f1": ftr, "test_counts": counts}
    # reference point: the single most prominent word per utterance (StressTest usually has one stressed word)
    by_clip = {}
    for r in test:
        by_clip.setdefault(r["clip"], []).append(r)
    top = {id(max(rs, key=lambda r: rule_score(r["z"], weighted))) for rs in by_clip.values()}
    (p, r, f), counts = _f1_of(test, lambda row: id(row) in top)
    report["top word per sentence (reference point)"] = {"test_precision": p, "test_recall": r, "test_f1": f,
                                                         "train_f1": None, "test_counts": counts}

    print(f"\nChosen on the train half: {params}\n(weighted alternative: {weighted})")
    print(f"\n{'detector':42} {'test P':>7} {'test R':>7} {'test F1':>8} {'train F1':>9}")
    fmt = lambda v: "   -" if v is None else f"{v:.2f}"   # noqa: E731
    for name, m in report.items():
        print(f"{name:42} {fmt(m['test_precision']):>7} {fmt(m['test_recall']):>7} {fmt(m['test_f1']):>8} "
              f"{fmt(m['train_f1']):>9}")
    print("\nThe test half was never used to choose the rule. Its F1 is the reliability of the emphasis label.\n"
          "'Top word per sentence' is only a reference point: it needs the sentence boundaries StressTest gives.")
    PARAMS_FILE.write_text(json.dumps({"source": args.source, "params": params, "weighted": weighted,
                                       "report": report}, indent=2), encoding="utf-8")
    print(f"Saved {PARAMS_FILE.relative_to(ROOT)}")
    return 0


def cmd_label_emphasis(args) -> int:
    if not PARAMS_FILE.exists():
        print("Run `emphasis` first: the rule has to be chosen and graded before it labels anything.")
        return 1
    saved = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    params = saved["params"]
    test_f1 = next(v["test_f1"] for k, v in saved["report"].items() if k.startswith("chosen rule"))
    folder = DATA / "ami"
    for ref_path in sorted(folder.glob("*.ref.json")):
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        tokens = [t for t in ref["tokens"] if t["end"] > t["start"]]
        audio = (folder / (ref_path.name[: -len(".ref.json")] + ".wav")).read_bytes()
        measured = prosody.measure_bytes(audio, tokens)
        if not measured:
            print(f"  {ref_path.name}: could not measure")
            continue
        marked, drawn = [], []
        for t, m in zip(tokens, measured["words"]):
            if t["kind"] != "word" or not m.get("z"):
                continue
            row = {"z": m["z"], "loud_db": m["loud_db"]}
            entry = {"text": t["text"], "start": t["start"], "end": t["end"]}
            if predict(row, params):
                marked.append(entry)
            elif stretched(row, params):
                drawn.append(entry)
        ref["emphasis_auto"] = marked
        ref["stretched_auto"] = drawn
        ref["emphasis_auto_meta"] = {
            "how": "evals/coach_score.py emphasis rule, applied to AMI's own word timings",
            "params": params, "stresstest_test_f1": test_f1, "chosen_on": saved["source"],
            "stretched": "longer than usual but not louder (thinking aloud); graded only by listening",
            "warning": "Detector output, not a human label. Never use it to grade the emphasis detector."}
        ref_path.write_text(json.dumps(ref, indent=1), encoding="utf-8")
        words = sum(1 for t in tokens if t["kind"] == "word")
        print(f"  {ref_path.name[:-9]:18} {len(marked)} stressed, {len(drawn)} stretched, of {words} words")
    print(f"\nLabel reliability (StressTest test half, F1): {test_f1:.2f}")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("score", "emphasis"):
        p = sub.add_parser(name)
        p.add_argument("--source", default="whisper", help="whisper, nyra-live or nyra-live-piecesN")
    sub.choices["score"].add_argument("--details", action="store_true", help="list the missed and extra events")
    sub.add_parser("label-emphasis")
    sub.add_parser("pauses", help="pause reference from the audio's silences; score both models on it")
    args = parser.parse_args()
    return {"score": cmd_score, "emphasis": cmd_emphasis, "label-emphasis": cmd_label_emphasis,
            "pauses": cmd_pauses}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
