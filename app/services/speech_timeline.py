"""
speech_timeline.py — Everything measured, placed on the recording's timeline
===============================================================================
Input: tokens (speech_tokens.py) and, optionally, per-token prosody
(prosody.py). Output:

  • `events`: one time-ordered list — words, fillers, repetitions, cut-offs,
    false starts, corrections, sounds, pauses — each with its timestamps and
    measurements;
  • `lines`: the speech split into phrases (at sentence ends, long pauses, or
    every ~12 words) with each phrase's pace;
  • `metrics`: the summary numbers in the shape /api/transcribe already
    returns, so the page and the current coach prompt keep working;
  • `render_text()`: a compact annotated transcript for the coach LLM, e.g.

      [0:04.2] So [FILLER um] we grew revenue [PAUSE 1.4s] by *forty*(+6dB +3st) percent.
      [0:11.8] and [REPEAT that] that's why we... {fast 205 wpm}

    small enough for Groq's per-minute token budget.
"""

from typing import Optional

from app.services.speech_tokens import SPOKEN_KINDS, bare, ends_sentence

PAUSE_SHOW_SEC = 0.5          # gaps at least this long appear in the rendered text
LONG_PAUSE_SEC = 0.7          # same threshold as the Whisper path (services/stt.py)
LINE_MAX_WORDS = 12
FAST_WPM, SLOW_WPM = 180, 110  # the "too fast" / "too slow" bands of services/stt.py
MIN_LINE_WORDS_FOR_PACE, MIN_LINE_SEC_FOR_PACE = 5, 2.0

_TAG = {"filler": "FILLER", "repetition": "REPEAT", "cutoff": "CUTOFF", "disfluent": "FALSE START",
        "correction": "CORRECTED", "sound": "SOUND"}


def build(tokens: list, prosody: Optional[dict] = None, duration: Optional[float] = None) -> dict:
    """Tokens (+ prosody) → {"events", "lines", "metrics", "prosody_summary"}."""
    per_word = (prosody or {}).get("words") or [None] * len(tokens)
    events, gaps = [], []
    for i, tok in enumerate(tokens):
        if i:
            gap = tok["start"] - tokens[i - 1]["end"]
            if gap >= PAUSE_SHOW_SEC:
                events.append({"type": "pause", "start": round(tokens[i - 1]["end"], 2),
                               "end": round(tok["start"], 2), "seconds": round(gap, 2)})
            if gap > 0:
                gaps.append(gap)
        event = {"type": tok["kind"], "text": tok["text"], "start": round(tok["start"], 2),
                 "end": round(tok["end"], 2), "intended": tok.get("intended")}
        if per_word[i]:
            event["prosody"] = per_word[i]
        events.append(event)

    lines = _lines(tokens)
    spoken = [t for t in tokens if t["kind"] in SPOKEN_KINDS]
    fillers = [t for t in tokens if t["kind"] == "filler"]
    total = duration or (tokens[-1]["end"] if tokens else 0.0)
    filler_counts: dict = {}
    for t in fillers:
        key = bare(t["text"]) or t["text"]
        filler_counts[key] = filler_counts.get(key, 0) + 1
    paced = [ln for ln in lines if ln["wpm"] is not None]
    fastest = max(paced, key=lambda ln: ln["wpm"], default=None)
    slowest = min(paced, key=lambda ln: ln["wpm"], default=None)
    counted = len(spoken) + len(fillers)
    kinds: dict = {}
    for t in tokens:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1

    metrics = {
        "duration_sec": round(total, 2) if total else None,
        "word_count": len(spoken),
        "wpm": round(len(spoken) / total * 60, 1) if total else 0.0,
        "filler_words": filler_counts,
        "filler_count": len(fillers),
        "filler_rate_pct": round(len(fillers) / counted * 100, 1) if counted else 0.0,
        "repeated_words": kinds.get("repetition", 0),
        "disfluencies": {k: v for k, v in kinds.items() if k != "word"},
        "long_pauses": sum(1 for g in gaps if g >= LONG_PAUSE_SEC),
        "longest_pause_sec": round(max(gaps), 1) if gaps else 0.0,
        "think_time_sec": round(tokens[0]["start"], 2) if tokens else None,
        "fastest_stretch": {"wpm": fastest["wpm"], "text": fastest["text"]} if fastest else None,
        "slowest_stretch": {"wpm": slowest["wpm"], "text": slowest["text"]} if slowest else None,
    }
    return {"events": events, "lines": lines, "metrics": metrics,
            "prosody_summary": (prosody or {}).get("summary")}


def _lines(tokens: list) -> list:
    """Split at sentence ends, long pauses and every LINE_MAX_WORDS words; each line gets its pace."""
    lines, current = [], []

    def close():
        if not current:
            return
        words = sum(1 for t in current if t["kind"] in SPOKEN_KINDS)
        span = current[-1]["end"] - current[0]["start"]
        wpm = round(words / span * 60) if words >= MIN_LINE_WORDS_FOR_PACE and span >= MIN_LINE_SEC_FOR_PACE else None
        lines.append({"start": round(current[0]["start"], 2), "end": round(current[-1]["end"], 2),
                      "text": " ".join(t["text"] for t in current), "first": current[0]["index"],
                      "last": current[-1]["index"], "wpm": wpm})
        current.clear()

    for i, tok in enumerate(tokens):
        if current and tok["start"] - tokens[i - 1]["end"] >= LONG_PAUSE_SEC:
            close()
        current.append({**tok, "index": i})
        if ends_sentence(tok["text"]) or sum(1 for t in current if t["kind"] in SPOKEN_KINDS) >= LINE_MAX_WORDS:
            close()
    close()
    return lines


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def _word_text(event: dict, validated_only: bool = True) -> str:
    text = event["text"]
    kind = event["type"]
    if kind in _TAG:
        if kind == "correction" and event.get("intended"):
            return f"[CORRECTED {text}→{event['intended']}]"
        return f"[{_TAG[kind]} {text}]"
    if validated_only:
        return text
    p = event.get("prosody") or {}
    if p.get("emphasis"):
        bits = [f"{p['loud_db']:+.0f}dB" if p.get("loud_db") is not None else "",
                f"{p['pitch_st']:+.0f}st" if p.get("pitch_st") is not None else ""]
        return f"*{text}*({' '.join(b for b in bits if b)})"
    if p.get("quiet"):
        return f"{text}(quiet {p['loud_db']:+.0f}dB)"
    return text


VALIDATED_LEGEND = ("Legend: [FILLER x] [REPEAT x] [CUTOFF x] [FALSE START x] [CORRECTED x→y] [SOUND x] "
                    "[PAUSE n s]; {fast/slow n wpm} = pace of that line.")


def render_text(timeline: dict, validated_only: bool = True) -> str:
    """
    The compact annotated transcript described in the module docstring, with a header of totals.
    validated_only (the default, and what the coach receives): only signals measured against human labels
    (docs/COACH_EVAL.md) — fillers, repeats, cut-offs, false starts, corrections, sounds, pauses, pace.
    Emphasis, quiet words and the voice summary are left out until a detector for them is validated.
    """
    m = timeline["metrics"]
    head = [f"Duration {m['duration_sec']}s, {m['word_count']} words, {m['wpm']} wpm overall; "
            f"fillers {m['filler_count']} ({m['filler_rate_pct']}%); long pauses {m['long_pauses']}"
            f" (longest {m['longest_pause_sec']}s)."]
    ps = None if validated_only else timeline.get("prosody_summary")
    if validated_only:
        head.append(VALIDATED_LEGEND)
    elif ps:
        head.append(f"Voice: pitch range {ps['pitch_range_st']} semitones"
                    f"{' (narrow)' if ps.get('pitch_range_narrow') else ''}, loudness spread {ps['loudness_spread_db']} dB, "
                    f"loudness trend {ps['loudness_trend_db']} dB start→end, {ps['emphasised_words']} emphasised word(s) "
                    f"(heuristic), {ps['quiet_words']} quiet word(s).")
    if not validated_only:
        head.append("Legend: [FILLER x] [REPEAT x] [CUTOFF x] [FALSE START x] [CORRECTED x→y] [SOUND x] "
                    "[PAUSE n s]; *word*(+dB +semitones) = emphasised; word(quiet) = well below the speaker's level; "
                    "{fast/slow n wpm} = pace of that line.")

    words_by_index = [e for e in timeline["events"] if e["type"] != "pause"]
    pauses_before = {}
    for i, e in enumerate(timeline["events"]):
        if e["type"] == "pause" and i + 1 < len(timeline["events"]):
            pauses_before[id(timeline["events"][i + 1])] = e["seconds"]

    out = []
    for line in timeline["lines"]:
        parts = []
        for idx in range(line["first"], line["last"] + 1):
            event = words_by_index[idx]
            gap = pauses_before.get(id(event))
            if gap is not None and idx != line["first"]:
                parts.append(f"[PAUSE {gap:.1f}s]")
            parts.append(_word_text(event, validated_only))
        tail = ""
        if line["wpm"] is not None and (line["wpm"] >= FAST_WPM or line["wpm"] < SLOW_WPM):
            tail = f" {{{'fast' if line['wpm'] >= FAST_WPM else 'slow'} {line['wpm']} wpm}}"
        lead = pauses_before.get(id(words_by_index[line["first"]]))
        prefix = f"[PAUSE {lead:.1f}s] " if lead is not None else ""
        out.append(f"[{_clock(line['start'])}] {prefix}{' '.join(parts)}{tail}")
    return "\n".join(head + out)
