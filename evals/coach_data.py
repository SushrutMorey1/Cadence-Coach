"""
coach_data.py — Fetch the Coach's reference data (small, labelled, independent)
==================================================================================
Two public sets, chosen so every Coach measurement has a human reference:

  AMI Meeting Corpus (University of Edinburgh, CC BY 4.0)
      Real unscripted meetings, one close-talk headset per speaker. The manual
      annotations time every word and mark fillers (as words: "um", "uh"),
      cut-off words (trunc="true"), interruption points (disfmarker) and
      laughter/coughs (vocalsound); repeats show as repeated words. Only the
      standard ASR TEST meetings are used: CrisperWhisper's authors have
      reported results on AMI, so its training meetings may be in their data.
      Word times come from AMI's automatic alignment, not hand marking.

  StressTest (Hebrew University, 2025, CC BY-NC 4.0)
      218 recordings of sentences with the stressed word(s) marked by the
      authors. Used to learn and grade the emphasis detector (coach_score.py);
      split in half BY SENTENCE so the same sentence never sits on both sides.

Downloads stay small: AMI's 22 MB label zip, a 3-minute byte range of each
chosen speaker's headset recording (~6 MB), and StressTest's 67 MB parquet.

    python -m evals.coach_data fetch            # both sets
    python -m evals.coach_data fetch --only ami

Everything goes to evals/out/coach_data/ (git-ignored):
    ami/<clip>.wav + <clip>.ref.json, stresstest/<clip>.wav + <clip>.ref.json
"""

import argparse
import hashlib
import json
import struct
import sys
import time
import wave
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evals" / "out" / "coach_data"

AMI_LABELS_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AMI_AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Headset-{c}.wav"
AMI_MEETINGS = ("ES2004a", "IS1009a", "TS3003a", "EN2002a")     # one per test-set series
AMI_WINDOW_SEC = 180.0
AMI_ATTRIBUTION = ("AMI Meeting Corpus, University of Edinburgh et al., CC BY 4.0, "
                   "https://groups.inf.ed.ac.uk/ami/corpus/ (excerpt; times shifted to the excerpt)")
AMI_FILLERS = {"um", "uh", "er", "erm", "ah", "eh", "hmm", "mm"}
AMI_BACKCHANNELS = {"mm-hmm", "uh-huh", "mm-mm", "uh-uh"}       # listener noises, not hesitation
REPEAT_MAX_WORDS = 4          # phrase repeats up to this long ("if it's really, if it's really")
REPEAT_MAX_GAP_SEC = 1.0

STRESSTEST_URL = "https://huggingface.co/datasets/slprl/StressTest/resolve/main/data/test-00000-of-00001.parquet"
STRESSTEST_ATTRIBUTION = ("StressTest (Yosha et al., 2025, arXiv:2505.22765), CC BY-NC 4.0, "
                          "https://huggingface.co/datasets/slprl/StressTest")


def _get(url: str, headers=None, timeout=300, attempts=6) -> bytes:
    """GET with retries: the AMI mirror answers 503 intermittently (seen 25 Nov 2026)."""
    for attempt in range(1, attempts + 1):
        try:
            r = httpx.get(url, headers=headers or {}, timeout=timeout, follow_redirects=True)
            if r.status_code < 500:
                r.raise_for_status()
                return r.content
            reason = f"HTTP {r.status_code}"
        except httpx.TransportError as exc:
            reason = type(exc).__name__
        if attempt < attempts:
            wait = 3 * attempt
            print(f"    {reason}; retrying in {wait} s ({attempt}/{attempts - 1})")
            time.sleep(wait)
    raise RuntimeError(f"{url} kept failing ({reason})")


# ── AMI ─────────────────────────────────────────────────────────────

def _ami_tokens(words_xml: bytes) -> list:
    """AMI words XML → [{"text", "start", "end", "kind"}] in time order (punctuation and gaps dropped)."""
    root = ET.fromstring(words_xml)
    items = []
    for el in root:
        tag = el.tag.split("}")[-1]
        start, end = el.get("starttime"), el.get("endtime")
        if start is None or end is None:
            continue
        start, end = float(start), float(end)
        if tag == "w":
            if el.get("punc") == "true":
                if items:                                   # keep sentence ends for readability only
                    items[-1]["text"] += (el.text or "").strip()
                continue
            text = (el.text or "").strip()
            low = text.lower()
            kind = ("cutoff" if el.get("trunc") == "true" else "filler" if low in AMI_FILLERS
                    else "backchannel" if low in AMI_BACKCHANNELS else "word")
            items.append({"text": text, "start": start, "end": end, "kind": kind})
        elif tag == "vocalsound":
            items.append({"text": f"[{el.get('type', 'sound')}]", "start": start, "end": end, "kind": "sound"})
        elif tag == "disfmarker":
            items.append({"text": "", "start": start, "end": end, "kind": "interruption"})
    items.sort(key=lambda t: (t["start"], t["end"]))
    mark_repeats([t for t in items if t["kind"] in ("word", "repetition")])
    return items


def mark_repeats(spoken: list, max_n: int = REPEAT_MAX_WORDS) -> None:
    """
    Repeats, single words or phrases: when words i..i+n-1 are said again straight away ("I hate I hate",
    "the the"), the EARLIER copy is the repetition (Nyra's convention too). Longest phrases first.
    """
    norm = [t["text"].lower().strip(".,?!;:\"'") for t in spoken]
    i = 0
    while i < len(spoken):
        for n in range(max_n, 0, -1):
            first, second = norm[i:i + n], norm[i + n:i + 2 * n]
            if len(second) == n and first == second and all(first) \
                    and spoken[i + n]["start"] - spoken[i + n - 1]["end"] < REPEAT_MAX_GAP_SEC:
                for t in spoken[i:i + n]:
                    t["kind"] = "repetition"
                i += n - 1
                break
        i += 1


def _best_window(tokens: list, length: float) -> tuple:
    """The `length`-second stretch with the most of the speaker's words, cut at word boundaries."""
    spoken = [t for t in tokens if t["kind"] not in ("interruption",)]
    best, best_count = (0.0, length), -1
    for i, first in enumerate(spoken):
        t0 = max(0.0, first["start"] - 0.3)
        inside = [t for t in spoken[i:] if t["end"] <= t0 + length]
        if len(inside) > best_count:
            best_count = len(inside)
            best = (t0, min(t0 + length, inside[-1]["end"] + 0.3))
    return best


def _wav_layout(header: bytes) -> dict:
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt = 12, None
    while pos + 8 <= len(header):
        cid, size = header[pos:pos + 4], struct.unpack("<I", header[pos + 4:pos + 8])[0]
        if cid == b"fmt ":
            _, ch, rate, byte_rate, align, bits = struct.unpack("<HHIIHH", header[pos + 8:pos + 24])
            fmt = {"channels": ch, "rate": rate, "byte_rate": byte_rate, "align": align, "bits": bits}
        if cid == b"data":
            if not fmt:
                raise ValueError("WAV data before fmt")
            return {**fmt, "data_offset": pos + 8}
        pos += 8 + size + (size % 2)
    raise ValueError("no data chunk in the first bytes")


def fetch_ami(out: Path, cache: Path, relabel: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    zpath = cache / "ami_public_manual_1.6.2.zip"
    if not zpath.exists():
        print("AMI labels: downloading the 22 MB annotation zip ...")
        zpath.write_bytes(_get(AMI_LABELS_URL))
    z = zipfile.ZipFile(zpath)
    meetings = ET.fromstring(z.read("corpusResources/meetings.xml"))
    for meeting in AMI_MEETINGS:
        node = next(m for m in meetings.iter() if m.get("observation") == meeting)
        agents = {s.get("nxt_agent"): s for s in node if s.tag.split("}")[-1] == "speaker"}
        per_agent = {}
        for agent in agents:
            name = f"words/{meeting}.{agent}.words.xml"
            if name in z.namelist():
                per_agent[agent] = _ami_tokens(z.read(name))
        agent = max(per_agent, key=lambda a: sum(1 for t in per_agent[a] if t["kind"] == "word"))
        speaker = agents[agent]
        clip = f"ami_{meeting}_{agent}"
        wav_path, ref_path = out / f"{clip}.wav", out / f"{clip}.ref.json"
        if wav_path.exists() and ref_path.exists():
            if relabel:      # rebuild the labels from the zip for the same window; the audio stays as it is
                old = json.loads(ref_path.read_text(encoding="utf-8"))
                t0, t1 = old["window_in_meeting"]
                old["tokens"] = [{**t, "start": round(t["start"] - t0, 3), "end": round(t["end"] - t0, 3)}
                                 for t in per_agent[agent] if t["start"] >= t0 and t["end"] <= t1]
                old.pop("emphasis_auto", None)
                old.pop("emphasis_auto_meta", None)
                ref_path.write_text(json.dumps(old, indent=1), encoding="utf-8")
                print(f"  {clip}: labels rebuilt ({sum(1 for t in old['tokens'] if t['kind'] == 'repetition')} "
                      f"repeated words)")
            else:
                print(f"  {clip}: already fetched")
            continue
        t0, t1 = _best_window(per_agent[agent], AMI_WINDOW_SEC)
        url = AMI_AUDIO_URL.format(m=meeting, c=speaker.get("channel"))
        layout = _wav_layout(_get(url, {"Range": "bytes=0-4095"}))
        first = layout["data_offset"] + int(t0 * layout["rate"]) * layout["align"]
        last = layout["data_offset"] + int(t1 * layout["rate"]) * layout["align"] - 1
        pcm = _get(url, {"Range": f"bytes={first}-{last}"})
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(layout["channels"])
            w.setsampwidth(layout["bits"] // 8)
            w.setframerate(layout["rate"])
            w.writeframes(pcm[: len(pcm) - len(pcm) % layout["align"]])
        tokens = [{**t, "start": round(t["start"] - t0, 3), "end": round(t["end"] - t0, 3)}
                  for t in per_agent[agent] if t["start"] >= t0 and t["end"] <= t1]
        ref = {"source": "AMI", "meeting": meeting, "agent": agent, "speaker": speaker.get("global_name"),
               "channel": speaker.get("channel"), "window_in_meeting": [round(t0, 3), round(t1, 3)],
               "duration": round(t1 - t0, 3), "attribution": AMI_ATTRIBUTION,
               "notes": "Reference covers this speaker only; other speakers may be faintly audible (crosstalk).",
               "tokens": tokens}
        ref_path.write_text(json.dumps(ref, indent=1), encoding="utf-8")
        kinds = {}
        for t in tokens:
            kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
        print(f"  {clip}: {t1 - t0:.0f} s from {t0:.0f} s, {len(pcm) / 1e6:.1f} MB, labels {kinds}")


# ── StressTest ──────────────────────────────────────────────────────

def split_for(text_id: str) -> str:
    """Deterministic half of a sentence: every stress version of one sentence lands on the same side."""
    return "train" if int(hashlib.md5(text_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def fetch_stresstest(out: Path, cache: Path) -> None:
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=True)
    ppath = cache / "stresstest.parquet"
    if not ppath.exists():
        print("StressTest: downloading the 67 MB parquet ...")
        ppath.write_bytes(_get(STRESSTEST_URL))
    table = pq.read_table(ppath).to_pylist()
    counts = {"train": 0, "test": 0}
    for row in table:
        clip = f"st_{row['interpretation_id']}".replace("/", "_")
        audio = row["audio"]["bytes"]
        ext = ".wav" if audio[:4] == b"RIFF" else ".flac" if audio[:4] == b"fLaC" else ".mp3"
        split = split_for(str(row["transcription_id"]))
        counts[split] += 1
        (out / f"{clip}{ext}").write_bytes(audio)
        pattern = row["stress_pattern"] or {}
        (out / f"{clip}.ref.json").write_text(json.dumps({
            "source": "StressTest", "text": row["transcription"], "transcription_id": row["transcription_id"],
            "split": split, "stressed_words": pattern.get("words") or [],
            "stressed_indices": pattern.get("indices") or [], "binary": pattern.get("binary") or [],
            "attribution": STRESSTEST_ATTRIBUTION}, indent=1), encoding="utf-8")
    print(f"StressTest: {len(table)} clips, {counts['train']} train / {counts['test']} test (split by sentence)")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--only", choices=("ami", "stresstest"))
    fetch.add_argument("--relabel", action="store_true", help="rebuild AMI labels for the clips already fetched")
    args = parser.parse_args()
    cache = OUT / "_downloads"
    cache.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "ami"):
        fetch_ami(OUT / "ami", cache, relabel=args.relabel)
    if args.only in (None, "stresstest"):
        fetch_stresstest(OUT / "stresstest", cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())

