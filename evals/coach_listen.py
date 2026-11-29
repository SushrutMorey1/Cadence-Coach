"""
coach_listen.py — A blind listening check of the emphasis detector on unscripted speech
==========================================================================================
StressTest (read sentences) graded the detector at F1 0.67, but read speech has
almost no thinking-aloud. On AMI's meetings the detector also marks small words
("and", "to"), which may be real stress or a word stretched while thinking.
Only a listener can tell, so:

    python -m evals.coach_listen prepare      # 30 short clips + a sheet to fill in
    (listen, fill evals/out/coach_listen/answers.csv)
    python -m evals.coach_listen score        # what the marked words really were

The 30 items are 20 words the detector marked and 10 ordinary words it did not
mark, shuffled with a fixed seed. Nothing in the clips or the sheet says which is
which (the key is in key.json: do not open it before answering), so knowing the
detector's choice cannot colour what you hear. Each clip is the word with about a
second of speech either side; the sheet shows the words around it with the target
in [[double brackets]].

Answer per item: s = stressed (said with emphasis), h = stretched while thinking
(drawn out, hesitant), n = neither (an ordinary word).
"""

import argparse
import csv
import json
import random
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services import prosody  # noqa: E402

AMI = ROOT / "evals" / "out" / "coach_data" / "ami"
OUT = ROOT / "evals" / "out" / "coach_listen"
MARKED_ITEMS, CONTROL_ITEMS, SEED = 20, 10, 7
# Batch 2 (after the stressed/stretched split): fresh words only, never ones from batch 1.
BATCH2 = {"stressed": 12, "stretched": 10, "not marked": 8}
CONTEXT_SEC, CONTEXT_WORDS = 1.0, 6
MIN_WORD_SEC = 0.12          # too short to judge by ear


def _cut(wav_path: Path, start: float, end: float, out_path: Path) -> None:
    with wave.open(str(wav_path), "rb") as src:
        rate, width, ch = src.getframerate(), src.getsampwidth(), src.getnchannels()
        first = max(0, int(start * rate))
        src.setpos(min(first, src.getnframes()))
        frames = src.readframes(max(0, int(end * rate) - first))
    with wave.open(str(out_path), "wb") as dst:
        dst.setnchannels(ch)
        dst.setsampwidth(width)
        dst.setframerate(rate)
        dst.writeframes(frames)


def batch_dir(batch: int) -> Path:
    return OUT if batch == 1 else OUT / f"batch{batch}"


def cmd_prepare(args) -> int:
    refs = sorted(AMI.glob("*.ref.json"))
    if not refs or "emphasis_auto" not in json.loads(refs[0].read_text(encoding="utf-8")):
        print("Run `python -m evals.coach_score label-emphasis` first.")
        return 1
    out_dir = batch_dir(args.batch)
    if (out_dir / "key.json").exists() and not args.force:
        print(f"{out_dir.relative_to(ROOT)} already has a batch (answers may be in it). Use --force to replace it.")
        return 1
    used = set()
    if args.batch > 1:
        for b in range(1, args.batch):
            key_file = batch_dir(b) / "key.json"
            if key_file.exists():
                used |= {(it["clip"], round(it["start"], 3)) for it in json.loads(key_file.read_text(encoding="utf-8"))}
    rng = random.Random(SEED + args.batch - 1)
    marked, plain, drawn_out = [], [], []
    for ref_path in refs:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        clip = ref_path.name[: -len(".ref.json")]
        tokens = [t for t in ref["tokens"] if t["end"] > t["start"]]
        measured = prosody.measure_bytes((AMI / f"{clip}.wav").read_bytes(), tokens)["words"]
        flagged = {(round(e["start"], 3), round(e["end"], 3)) for e in ref["emphasis_auto"]}
        stretched = {(round(e["start"], 3), round(e["end"], 3)) for e in ref.get("stretched_auto", [])}
        for i, (t, m) in enumerate(zip(tokens, measured)):
            if t["kind"] != "word" or t["end"] - t["start"] < MIN_WORD_SEC or (clip, round(t["start"], 3)) in used:
                continue
            prev_kind = tokens[i - 1]["kind"] if i else None
            next_kind = tokens[i + 1]["kind"] if i + 1 < len(tokens) else None
            gap_after = tokens[i + 1]["start"] - t["end"] if i + 1 < len(tokens) else None
            item = {"clip": clip, "index": i, "word": t["text"], "start": t["start"], "end": t["end"],
                    "loud_db": m["loud_db"], "pitch_st": m["pitch_st"], "stretch": m["stretch"], "z": m.get("z"),
                    "next_to_filler": "filler" in (prev_kind, next_kind),
                    "pause_after_sec": round(gap_after, 2) if gap_after is not None else None,
                    "context": " ".join(
                        (f"[[{x['text']}]]" if j == i else x["text"])
                        for j, x in enumerate(tokens[max(0, i - CONTEXT_WORDS): i + CONTEXT_WORDS + 1],
                                              start=max(0, i - CONTEXT_WORDS)) if x["text"])}
            span = (round(t["start"], 3), round(t["end"], 3))
            (marked if span in flagged else drawn_out if span in stretched else plain).append(item)
    # spread over the four speakers: equal draws per clip where possible
    def draw(pool, n):
        by_clip = {}
        for it in pool:
            by_clip.setdefault(it["clip"], []).append(it)
        picked, clips = [], sorted(by_clip)
        while len(picked) < n and any(by_clip.values()):
            for c in clips:
                if by_clip[c] and len(picked) < n:
                    picked.append(by_clip[c].pop(rng.randrange(len(by_clip[c]))))
        return picked
    if args.batch == 1:
        items = [{**it, "detector": "marked"} for it in draw(marked, MARKED_ITEMS)] + \
                [{**it, "detector": "not marked"} for it in draw(plain, CONTROL_ITEMS)]
    else:
        pools = {"stressed": marked, "stretched": drawn_out, "not marked": plain}
        items = [{**it, "detector": group} for group, n in BATCH2.items() for it in draw(pools[group], n)]
    rng.shuffle(items)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("item_*.wav"):
        old.unlink()
    with open(out_dir / "answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "file", "context (target in [[ ]])", "answer s/h/n", "note (optional)"])
        for k, it in enumerate(items, 1):
            name = f"item_{k:02d}.wav"
            _cut(AMI / f"{it['clip']}.wav", it["start"] - CONTEXT_SEC, it["end"] + CONTEXT_SEC, out_dir / name)
            it["item"], it["file"] = k, name
            w.writerow([k, name, it["context"], "", ""])
    (out_dir / "key.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    print(f"{len(items)} clips written to {out_dir.relative_to(ROOT)}\\ with answers.csv.\n"
          "Listen to each item_NN.wav, find the [[word]], and type s, h or n in the 'answer' column:\n"
          "  s = stressed   h = stretched while thinking   n = neither\n"
          "Do not open key.json until you are done.")
    return 0


RANDOM_FIRST_BATCH, RANDOM_BATCHES, RANDOM_BATCH_SIZE = 3, 4, 50


def cmd_prepare_random(args) -> int:
    """
    Batches 3–6: words drawn at RANDOM (no detector involved), equal numbers per speaker, cut on Nyra's
    word timings (the ones the models use). These become conversational training and test labels.
    """
    from evals import coach_stt

    used = []
    for b in (1, 2):
        key_file = batch_dir(b) / "key.json"
        if key_file.exists():
            used += [(it["clip"], it["start"], it["end"]) for it in json.loads(key_file.read_text(encoding="utf-8"))]
    first = batch_dir(RANDOM_FIRST_BATCH) / "key.json"
    if first.exists() and not args.force:
        print(f"{first.parent.relative_to(ROOT)} already exists (answers may be in it). Use --force to replace batches 3–6.")
        return 1
    rng = random.Random(SEED + 100)
    pools = {}
    for ref_path in sorted(AMI.glob("*.ref.json")):
        clip = ref_path.name[: -len(".ref.json")]
        result = coach_stt.analyse("nyra-live", AMI / f"{clip}.wav")
        if result is None:
            print(f"{clip}: no Nyra transcript; run coach_stt transcribe --live on the AMI clips first.")
            return 1
        events = [e for e in result[1]["events"] if e["type"] != "pause"]
        pool = []
        for i, e in enumerate(events):
            if e["type"] != "word" or e["end"] - e["start"] < MIN_WORD_SEC:
                continue
            if any(c == clip and min(e["end"], u_end) - max(e["start"], u_start) > 0 for c, u_start, u_end in used):
                continue                                   # already labelled in batch 1 or 2
            context = " ".join((f"[[{x['text']}]]" if j == i else x["text"])
                               for j, x in enumerate(events[max(0, i - CONTEXT_WORDS): i + CONTEXT_WORDS + 1],
                                                     start=max(0, i - CONTEXT_WORDS)) if x["text"])
            pool.append({"clip": clip, "event_index": i, "word": e["text"], "start": e["start"], "end": e["end"],
                         "timings": "nyra", "detector": "random", "context": context})
        rng.shuffle(pool)
        pools[clip] = pool
    per_clip = RANDOM_BATCHES * RANDOM_BATCH_SIZE // len(pools)
    for clip, pool in pools.items():
        if len(pool) < per_clip:
            print(f"{clip}: only {len(pool)} unlabelled words, need {per_clip}.")
            return 1
    chosen = {clip: pool[:per_clip] for clip, pool in pools.items()}
    share = RANDOM_BATCH_SIZE // len(pools)
    for b in range(RANDOM_BATCHES):
        items = [it for clip in sorted(chosen) for it in chosen[clip][b * share:(b + 1) * share]]
        rng.shuffle(items)
        out_dir = batch_dir(RANDOM_FIRST_BATCH + b)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("item_*.wav"):
            old.unlink()
        with open(out_dir / "answers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item", "file", "context (target in [[ ]])", "answer s/h/n", "note (optional)"])
            for k, it in enumerate(items, 1):
                name = f"item_{k:02d}.wav"
                _cut(AMI / f"{it['clip']}.wav", it["start"] - CONTEXT_SEC, it["end"] + CONTEXT_SEC, out_dir / name)
                it["item"], it["file"] = k, name
                w.writerow([k, name, it["context"], "", ""])
        (out_dir / "key.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
        print(f"  batch {RANDOM_FIRST_BATCH + b}: {len(items)} random words -> {out_dir.relative_to(ROOT)}")
    return 0


WARMUP_ITEMS = 8


def cmd_prepare_relabel(args) -> int:
    """
    A second, independent pass over every conversational item already labelled (batches 1–6). The first
    answers are kept untouched; the same clips come back under new numbers in a new order, so the second
    pass cannot lean on memory. Comparing the two passes measures how consistently the labels can be made.
    Also writes a warm-up: StressTest sentences with known stressed words, to tune the ear first.
    """
    import shutil

    rng = random.Random(SEED + 200)
    made = 0
    for b in range(1, 7):
        src = batch_dir(b)
        if not (src / "key.json").exists():
            continue
        dst = src / "relabel"
        if (dst / "answers.csv").exists() and not args.force:
            print(f"{dst.relative_to(ROOT)} already exists (answers may be in it). Use --force to replace.")
            return 1
        items = json.loads((src / "key.json").read_text(encoding="utf-8"))
        order = list(range(len(items)))
        rng.shuffle(order)
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob("item_*.wav"):
            old.unlink()
        mapping = []
        with open(dst / "answers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item", "file", "context (target in [[ ]])", "answer s/h/n", "note (optional)"])
            for k, idx in enumerate(order, 1):
                it = items[idx]
                name = f"item_{k:02d}.wav"
                shutil.copyfile(src / it["file"], dst / name)
                w.writerow([k, name, it["context"], "", ""])
                mapping.append({"item": k, "first_pass_item": it["item"]})
        (dst / "key.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8")
        made += len(items)
        print(f"  batch {b}: {len(items)} items -> {dst.relative_to(ROOT)}")

    # warm-up: read sentences with known stress (train half, never used for grading)
    st = ROOT / "evals" / "out" / "coach_data" / "stresstest"
    refs = [json.loads(p.read_text(encoding="utf-8")) | {"clip": p.name[: -len(".ref.json")]}
            for p in sorted(st.glob("*.ref.json"))]
    refs = [r for r in refs if r["split"] == "train" and r["stressed_words"]]
    rng.shuffle(refs)
    warm = OUT / "warmup"
    warm.mkdir(parents=True, exist_ok=True)
    with open(warm / "sentences.txt", "w", encoding="utf-8") as f, \
            open(warm / "answers_after_listening.txt", "w", encoding="utf-8") as g:
        f.write("Warm-up: listen to each clip and decide which word is stressed. Then open\n"
                "answers_after_listening.txt to check. This only tunes the ear; nothing is scored.\n\n")
        for k, r in enumerate(refs[:WARMUP_ITEMS], 1):
            audio = next(p for p in st.glob(r["clip"] + ".*") if p.suffix.lower() in (".wav", ".flac", ".mp3"))
            shutil.copyfile(audio, warm / f"warmup_{k}{audio.suffix}")
            f.write(f"{k}. warmup_{k}{audio.suffix}: {r['text']}\n")
            g.write(f"{k}. stressed: {', '.join(r['stressed_words'])}   ({r['text']})\n")
    print(f"\n{made} items to re-label, plus a warm-up in {warm.relative_to(ROOT)}")
    return 0


def _pass_answers(b: int, second: bool) -> dict:
    """{first-pass item number: answer} for batch b, from the first pass or the re-label pass."""
    folder = batch_dir(b) / ("relabel" if second else "")
    path = folder / "answers.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = next(c for c in rows[0] if c.startswith("answer"))
    mapping = None
    if second:
        mapping = {m["item"]: m["first_pass_item"]
                   for m in json.loads((folder / "key.json").read_text(encoding="utf-8"))}
    out = {}
    for r in rows:
        a = (r[col] or "").strip().lower()[:1]
        if a in ("s", "h", "n"):
            out[mapping[int(r["item"])] if mapping else int(r["item"])] = a
    return out


def _kappa(pairs: list, labels) -> float:
    n = len(pairs)
    if not n:
        return float("nan")
    agree = sum(1 for a, b in pairs if a == b) / n
    pa = {lab: sum(1 for a, _ in pairs if a == lab) / n for lab in labels}
    pb = {lab: sum(1 for _, b in pairs if b == lab) / n for lab in labels}
    expected = sum(pa[lab] * pb[lab] for lab in labels)
    return (agree - expected) / (1 - expected) if expected < 1 else float("nan")


def cmd_agreement(args) -> int:
    """How often the second pass agrees with the first: raw agreement and Cohen's kappa."""
    total = []
    print(f"{'batch':8} {'items':>6} {'agree (s/h/n)':>14} {'kappa':>6} {'agree stressed?':>16} {'kappa':>6}")
    for b in range(1, 7):
        first, second = _pass_answers(b, False), _pass_answers(b, True)
        pairs = [(first[k], second[k]) for k in first if k in second]
        if not pairs:
            continue
        total += pairs
        bin_pairs = [(a == "s", c == "s") for a, c in pairs]
        print(f"{b:<8} {len(pairs):>6} {sum(a == c for a, c in pairs) / len(pairs):>14.0%} "
              f"{_kappa(pairs, 'shn'):>6.2f} {sum(a == c for a, c in bin_pairs) / len(pairs):>16.0%} "
              f"{_kappa(bin_pairs, (True, False)):>6.2f}")
    if not total:
        print("No re-label answers yet: fill the answers.csv files in each batchN\\relabel folder.")
        return 1
    bin_total = [(a == "s", c == "s") for a, c in total]
    print(f"{'all':8} {len(total):>6} {sum(a == c for a, c in total) / len(total):>14.0%} "
          f"{_kappa(total, 'shn'):>6.2f} {sum(a == c for a, c in bin_total) / len(total):>16.0%} "
          f"{_kappa(bin_total, (True, False)):>6.2f}")
    from collections import Counter
    flips = Counter((a, c) for a, c in total if a != c)
    print("\nChanges first -> second pass: " + ", ".join(f"{a}->{c} {n}" for (a, c), n in flips.most_common()))
    print("Kappa: 1 = perfectly consistent, 0 = no better than chance. Above ~0.6 is usually called substantial.")
    return 0


def cmd_score(args) -> int:
    out_dir = batch_dir(args.batch)
    key = {it["item"]: it for it in json.loads((out_dir / "key.json").read_text(encoding="utf-8"))}
    with open(out_dir / "answers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    answer_col = next(c for c in rows[0] if c.startswith("answer"))
    answered = []
    for row in rows:
        a = (row[answer_col] or "").strip().lower()[:1]
        if a in ("s", "h", "n"):
            answered.append({**key[int(row["item"])], "answer": a})
    if not answered:
        print("No answers yet: fill the 'answer s/h/n' column with s, h or n.")
        return 1
    names = {"s": "stressed", "h": "stretched (thinking)", "n": "neither"}
    print(f"{len(answered)} of {len(rows)} items answered.\n")
    for group in ("marked", "stressed", "stretched", "not marked"):
        g = [x for x in answered if x["detector"] == group]
        if not g:
            continue
        counts = {a: sum(1 for x in g if x["answer"] == a) for a in "shn"}
        print(f"Detector {group:10} ({len(g)}): " + ", ".join(f"{names[a]} {counts[a]}" for a in "shn"))
    print()
    if all(x["detector"] == "random" for x in answered):
        s = sum(1 for x in answered if x["answer"] == "s")
        print(f"Random words heard as stressed: {s}/{len(answered)} = {s / len(answered):.0%} "
              "(the base rate of stress in this speech)")
    for group, want in (("marked", "s"), ("stressed", "s"), ("stretched", "h")):
        g = [x for x in answered if x["detector"] == group]
        if g:
            hit = sum(1 for x in g if x["answer"] == want)
            print(f"Precision of '{group}' on unscripted speech (heard as {names[want]}): {hit}/{len(g)} = {hit / len(g):.2f}")
    if args.batch == 1:
        print("(StressTest test half, read speech: 0.67)")
    print("\nWhat the audio looked like, by your answer (all items):")
    print(f"  {'answer':22} {'n':>3} {'louder dB':>10} {'longer x':>9} {'pitch st':>9} {'next to filler':>15} {'pause after':>12}")
    for a in "shn":
        g = [x for x in answered if x["answer"] == a]
        if not g:
            continue
        avg = lambda k: sum(x[k] for x in g if x[k] is not None) / max(1, sum(1 for x in g if x[k] is not None))  # noqa: E731
        print(f"  {names[a]:22} {len(g):>3} {avg('loud_db'):>+10.1f} {avg('stretch'):>9.2f} {avg('pitch_st'):>+9.1f} "
              f"{sum(1 for x in g if x['next_to_filler']):>15} "
              f"{sum(1 for x in g if (x['pause_after_sec'] or 0) >= 0.3):>12}")
    print("\nIf 'stretched' words are long but not louder, a split into stressed (longer AND louder) and\n"
          "stretched (longer, not louder) is supported by what you heard.")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score"):
        p = sub.add_parser(name)
        p.add_argument("--batch", type=int, default=1, help="1 = first check; 2 = after the stressed/stretched split")
    sub.choices["prepare"].add_argument("--force", action="store_true", help="replace an existing batch")
    rnd = sub.add_parser("prepare-random", help="batches 3-6: 200 random words, no detector involved")
    rnd.add_argument("--force", action="store_true", help="replace existing batches 3-6")
    rel = sub.add_parser("prepare-relabel", help="second pass over batches 1-6 (first answers kept) + warm-up")
    rel.add_argument("--force", action="store_true", help="replace existing re-label sheets")
    sub.add_parser("agreement", help="compare the second pass with the first")
    args = parser.parse_args()
    return {"prepare": cmd_prepare, "score": cmd_score, "prepare-random": cmd_prepare_random,
            "prepare-relabel": cmd_prepare_relabel, "agreement": cmd_agreement}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
