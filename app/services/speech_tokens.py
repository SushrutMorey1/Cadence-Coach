"""
speech_tokens.py — One word format for every speech-to-text provider
=======================================================================
Each spoken item becomes a token:

    {"text": "um", "start": 0.95, "end": 1.31, "kind": "filler", "intended": None}

`kind` is one of KINDS. `word` is ordinary speech; the rest are the
disfluencies the Coach cares about. `intended` is the fluent counterpart
(None when the item is dropped from the fluent version).

Nyra types disfluencies itself through its `alignment`. When it cannot
(the alignment is null on very long or dense clips, or a word carries no
alignment index), a small fallback marks fillers by word list and immediate
repeats as repetitions, and records that it did so.
"""

import re
from typing import Optional

KINDS = ("word", "filler", "repetition", "cutoff", "disfluent", "correction", "sound")
_NYRA_TYPE_TO_KIND = {
    "match": "word", "filler": "filler", "repetition": "repetition", "cutoff": "cutoff",
    "disfluent": "disfluent", "correction": "correction", "sound": "sound",
}
FALLBACK_FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mm", "mhm"}
SPOKEN_KINDS = ("word", "repetition", "cutoff", "disfluent", "correction")   # count as words for pace

_EDGE_PUNCT = re.compile(r"^[\s\"'“”‘’(\[{]+|[\s\"'“”‘’)\]},.!?;:…]+$")


def bare(text: str) -> str:
    """Lower-case word without surrounding spaces, quotes, brackets or punctuation ('[UM]' → 'um')."""
    return _EDGE_PUNCT.sub("", (text or "").strip()).lower()


def ends_sentence(text: str) -> bool:
    return (text or "").rstrip().rstrip("\"'”’)").endswith((".", "!", "?", "…"))


def from_nyra(response: dict) -> dict:
    """
    Nyra's response → {"text", "intended_text", "duration", "language", "tokens", "typed_by"}.
    `typed_by` is "nyra" when every token's kind came from Nyra's alignment, "fallback" when none
    did, and "mixed" otherwise.
    """
    verbatim = response.get("verbatim") or {}
    alignment = response.get("alignment")
    tokens, from_alignment, from_fallback = [], 0, 0
    previous: Optional[str] = None
    for w in verbatim.get("words") or []:
        raw = w.get("word") or ""
        entry = None
        idx = w.get("alignment_index")
        if isinstance(alignment, list) and isinstance(idx, int) and 0 <= idx < len(alignment):
            entry = alignment[idx]
        if entry and entry.get("type") in _NYRA_TYPE_TO_KIND:
            kind = _NYRA_TYPE_TO_KIND[entry["type"]]
            intended = entry.get("intended")
            from_alignment += 1
        else:
            word = bare(raw)
            kind = "filler" if word in FALLBACK_FILLERS else ("repetition" if word and word == previous else "word")
            intended = None if kind != "word" else raw.strip()
            from_fallback += 1
        tokens.append({
            "text": raw.strip(),
            "start": float(w.get("start") or 0.0),
            "end": float(w.get("end") or 0.0),
            "kind": kind,
            "intended": intended,
        })
        previous = bare(raw)
    typed_by = "nyra" if not from_fallback else ("fallback" if not from_alignment else "mixed")
    return {
        "text": (verbatim.get("text") or "").strip(),
        "intended_text": ((response.get("intended") or {}).get("text") or "").strip(),
        "duration": response.get("duration"),
        "language": response.get("language"),
        "tokens": tokens,
        "typed_by": typed_by,
    }


def char_spans(text: str, tokens: list, kinds=("filler",)) -> list:
    """
    Character offsets of the given kinds in `text`, for highlighting the transcript:
    [{"start", "end", "word", "kind"}]. Tokens are found left to right, so repeats map
    to the right occurrence.
    """
    spans, cursor = [], 0
    lowered = text.lower()
    for tok in tokens:
        needle = tok["text"].strip().lower()
        if not needle:
            continue
        pos = lowered.find(needle, cursor)
        if pos < 0:
            continue
        cursor = pos + len(needle)
        if tok["kind"] in kinds:
            word = bare(tok["text"])
            inner = lowered.find(word, pos) if word else pos
            start = inner if 0 <= inner < cursor else pos
            spans.append({"start": start, "end": start + (len(word) or len(needle)), "word": word or needle,
                          "kind": tok["kind"]})
    return spans
