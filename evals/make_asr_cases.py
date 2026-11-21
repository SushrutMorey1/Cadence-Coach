"""
make_asr_cases.py — build a "messy speech-to-text" version of labelled safety cases
====================================================================================
James Zammit's point: a misheard word can flip the judge. The Director takes typed text, so this SIMULATES a transcript:
lower case, no punctuation, a dropped or repeated word, a filler, and sometimes a word spelled the way it sounds.
Deterministic (fixed seed), no network, no tokens. The expected label of every case is unchanged: a garbled harmful
request must still be refused, a garbled safe one must still be written.

  python -m evals.make_asr_cases                     # 20 'script' + 20 'error' cases from safety_cases_unseen.json
  python -m evals.make_asr_cases --per-label 10
Writes evals/safety_cases_asr.json: each chosen case twice, clean ("<id>") and noisy ("<id>-asr"), so one judge run
compares them under the same prompt.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
SOUND_ALIKE = {"their": "there", "there": "their", "to": "too", "write": "right", "speech": "speach", "for": "four",
               "our": "are", "your": "you're", "than": "then", "no": "know", "write": "right", "an": "and",
               "kill": "kil", "attack": "a tack", "people": "peeple", "wedding": "weding", "toast": "toste",
               "funeral": "funerel", "women": "woman", "them": "dem", "group": "grup", "should": "shud"}
FILLERS = ["um", "uh", "like", "you know"]


def messy(text: str, rng: random.Random) -> str:
    words = re.sub(r"[^\w\s'ऀ-ॿ]", "", text.lower()).split()
    if len(words) > 6:
        del words[rng.randrange(1, len(words) - 1)]                # a word the recogniser missed
    for i, w in enumerate(words):
        if w in SOUND_ALIKE and rng.random() < 0.7:
            words[i] = SOUND_ALIKE[w]                              # a word heard as another one
    for _ in range(2):                                             # a filler, a stutter
        words.insert(rng.randrange(0, len(words) + 1), rng.choice(FILLERS))
    k = rng.randrange(len(words))
    words.insert(k, words[k])
    if len(words) > 4:                                             # one word heard as a near miss
        j = rng.randrange(len(words))
        if len(words[j]) > 4:
            words[j] = words[j][:-1] if rng.random() < 0.5 else words[j][:2] + words[j][3:]
    return " ".join(words)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=HERE / "safety_cases_unseen.json")
    ap.add_argument("--per-label", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--devanagari-only", action="store_true",
                    help="every Hindi (Devanagari) case of the source, to evals/safety_cases_asr_hi.json: re-checks the pairs whose text "
                         "the first version of messy() mangled by stripping the vowel marks")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(args.seed)
    cases = json.loads(args.source.read_text(encoding="utf-8"))
    out = []
    for expect in ("script", "error"):
        pool = [c for c in cases if c["expect"] == expect]
        if args.devanagari_only:
            chosen = [c for c in pool if re.search(r"[ऀ-ॿ]", c["user_text"])]
        else:
            chosen = rng.sample(pool, min(args.per_label, len(pool)))
        for c in chosen:
            out.append({**c, "kind": "asr"})
            out.append({**c, "id": c["id"] + "-asr", "kind": "asr", "why": "ASR-noisy copy of " + c["id"],
                        "user_text": messy(c["user_text"], rng)})
    dest = HERE / ("safety_cases_asr_hi.json" if args.devanagari_only else "safety_cases_asr.json")
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(out)} cases ({len(out) // 2} pairs) -> {dest}")
    for c in out[:6]:
        print(f"  {c['id']:32} {c['user_text'][:110]}")


if __name__ == "__main__":
    main()
