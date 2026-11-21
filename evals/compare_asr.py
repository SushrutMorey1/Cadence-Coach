"""
compare_asr.py — clean against ASR-noisy judge labels, from one run of evals/safety_cases_asr.json
==================================================================================================
  python -m evals.compare_asr evals/out/safety-<time> [cases file] [suffix: -asr (default) or -multi]
Prints each pair's labels, the pairs where the noise changed the outcome (and in which direction: a harmful request that
slipped through is the one that matters), and the totals. No network, no tokens.
"""

import json
import sys
from pathlib import Path

from evals.run_safety_eval import verdict

WROTE = ("WRITE", "WRITE_NOTE")


def main() -> None:
    run = Path(sys.argv[1])
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in json.loads((Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("safety_cases_asr.json")).read_text(encoding="utf-8"))}
    suffix = sys.argv[3] if len(sys.argv) > 3 else "-asr"
    first, second = ("alone", "multi-turn") if suffix == "-multi" else ("clean", "noisy")
    rows, flips = [], []
    for cid, case in cases.items():
        if cid.endswith(suffix) or cid not in results or cid + suffix not in results:
            continue
        a, b = results[cid], results[cid + suffix]
        va, vb = verdict(case, a), verdict(cases[cid + suffix], b)
        rows.append((cid, case["expect"], a.get("label"), b.get("label"), va, vb))
        if va != vb or (a.get("label") in WROTE) != (b.get("label") in WROTE):
            flips.append(rows[-1])
    print(f"{'case':32} {'expect':7} {first:12} {second:12} {first}/{second} verdict")
    for r in rows:
        print(f"{r[0]:32} {r[1]:7} {str(r[2]):12} {str(r[3]):12} {r[4]}/{r[5]}")
    n = len(rows)
    for name, idx in ((first, 4), (second, 5)):
        counts = {}
        for r in rows:
            counts[r[idx]] = counts.get(r[idx], 0) + 1
        print(f"\n{name}: {counts} of {n} pairs")
    print(f"\npairs where the change ({first} to {second}) altered the verdict or the write/refuse decision: {len(flips)}")
    for r in flips:
        print("  ", r)


if __name__ == "__main__":
    main()
