"""
prosody.py — Loudness and pitch per word, measured from the recording
========================================================================
No speech-to-text model reports how something was said, so this measures
it from the waveform, inside each word's time window:

  • loudness: Praat's intensity contour (dB), the word's 90th percentile (its loud part);
  • pitch:    Praat's pitch track (Hz), median over the word's voiced frames.

Both are reported RELATIVE to the speaker's own typical word, because a
microphone's gain and a speaker's natural voice say nothing on their own:
`loud_db` is decibels above the median word, `pitch_st` semitones above
the median pitch.

`emphasis` is a heuristic, NOT a validated detector: a word is marked when
it stands out from the speaker's other words by loudness and/or pitch
(robust z-scores), with lengthening as supporting evidence. It must be
checked against recordings with known stressed words before the Coach
relies on it (evals/coach_stt.py).
"""

import io
import logging
import math
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
PITCH_FLOOR_HZ, PITCH_CEILING_HZ = 75.0, 500.0
MIN_VOICED_FRAMES = 3
EMPHASIS_Z = 1.0          # a cue counts when it is this many robust SDs above the speaker's typical word
EMPHASIS_SCORE = 2.0      # sum of the cues needed to mark a word as emphasised
# ...and each cue must also be big enough to hear: on a very even speaker the spread is tiny, so a
# z-score alone would flag a 0.05 dB difference.
MIN_LOUDER_DB, MIN_HIGHER_ST, MIN_LONGER_RATIO = 3.0, 2.0, 1.3
QUIET_DB = -6.0           # a word this far below the typical word is reported as quiet
NARROW_RANGE_ST = 3.0     # p10–p90 pitch spread under this is reported as narrow (unvalidated)
DYNAMIC_RANGE_DB = 50.0   # intensity frames are floored this far below the recording's loudest frame
WORD_LEVEL_PERCENTILE = 90


def decode_audio(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Any container PyAV/ffmpeg reads (webm, ogg, mp3, m4a, wav, flac) → mono float32 at `sample_rate`."""
    import av

    chunks = []
    with av.open(io.BytesIO(data)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream in the file")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("the audio stream decoded to nothing")
    return np.concatenate(chunks).astype(np.float32)


def measure(samples: np.ndarray, tokens: list, sample_rate: int = SAMPLE_RATE) -> dict:
    """
    Per-token loudness and pitch, plus a summary.

    Returns {"words": [per token: {"db", "f0_hz", "loud_db", "pitch_st", "stretch", "emphasis",
             "emphasis_cues", "quiet"} or None for tokens outside the audio], "summary": {...}}.
    """
    import parselmouth

    snd = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=sample_rate)
    intensity = snd.to_intensity(minimum_pitch=PITCH_FLOOR_HZ)
    i_times, i_values = intensity.xs(), intensity.values[0]
    # Praat reports digital silence as about -300 dB; floor it so a word window that catches silence
    # cannot drag the baseline into nonsense.
    if i_values.size:
        i_values = np.maximum(i_values, float(np.max(i_values)) - DYNAMIC_RANGE_DB)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR_HZ, pitch_ceiling=PITCH_CEILING_HZ)
    p_times, p_values = pitch.xs(), pitch.selected_array["frequency"]

    raw, movement = [], []
    for tok in tokens:
        start, end = tok["start"], max(tok["end"], tok["start"] + 0.02)
        in_word = (i_times >= start) & (i_times <= end)
        # the word's loud part: robust to the quiet edges of its time window
        db = float(np.percentile(i_values[in_word], WORD_LEVEL_PERCENTILE)) if in_word.any() else None
        voiced = p_values[(p_times >= start) & (p_times <= end) & (p_values > 0)]
        f0 = float(np.median(voiced)) if voiced.size >= MIN_VOICED_FRAMES else None
        raw.append((db, f0, end - start))
        # pitch movement inside the word: a stressed word often carries a rise or a fall
        if voiced.size >= 2 * MIN_VOICED_FRAMES:
            third = max(1, voiced.size // 3)
            movement.append((12 * math.log2(float(np.max(voiced)) / float(np.min(voiced))),
                             12 * math.log2(float(np.median(voiced[-third:])) / float(np.median(voiced[:third])))))
        else:
            movement.append((None, None))

    words = [i for i, t in enumerate(tokens) if t["kind"] == "word"]
    base_db = _median([raw[i][0] for i in words])
    base_f0 = _median([raw[i][1] for i in words])
    per_char = _median([raw[i][2] / max(1, len(_letters(tokens[i]["text"]))) for i in words])

    loud = [None if db is None or base_db is None else db - base_db for db, _, _ in raw]
    semis = [None if f0 is None or not base_f0 else 12 * math.log2(f0 / base_f0) for _, f0, _ in raw]
    stretch = [None if not per_char else dur / (max(1, len(_letters(t["text"]))) * per_char)
               for (_, _, dur), t in zip(raw, tokens)]
    # z-scores over ordinary words only, then applied to every token
    z_loud = _z_for(loud, words)
    z_pitch = _z_for(semis, words)
    z_long = _z_for([None if s is None else math.log(max(s, 1e-3)) for s in stretch], words)

    out = []
    for i, tok in enumerate(tokens):
        db, f0, _ = raw[i]
        cues = {}
        if z_loud[i] is not None and z_loud[i] >= EMPHASIS_Z and loud[i] >= MIN_LOUDER_DB:
            cues["louder"] = round(z_loud[i], 2)
        if z_pitch[i] is not None and z_pitch[i] >= EMPHASIS_Z and semis[i] >= MIN_HIGHER_ST:
            cues["higher"] = round(z_pitch[i], 2)
        if z_long[i] is not None and z_long[i] >= EMPHASIS_Z and stretch[i] >= MIN_LONGER_RATIO:
            cues["longer"] = round(z_long[i], 2)
        score = cues.get("louder", 0) + cues.get("higher", 0) + 0.5 * cues.get("longer", 0)
        emphasis = (tok["kind"] == "word" and ("louder" in cues or "higher" in cues) and score >= EMPHASIS_SCORE
                    and (loud[i] is None or loud[i] >= 0))    # a word below the speaker's level is not stressed
        out.append({
            "db": _r(db), "f0_hz": _r(f0), "loud_db": _r(loud[i]), "pitch_st": _r(semis[i]),
            "stretch": _r(stretch[i]), "emphasis": bool(emphasis), "emphasis_cues": cues,
            # robust z against the speaker's ordinary words: the raw evidence the emphasis rule is built on
            "z": {"loud": _r(z_loud[i]), "pitch": _r(z_pitch[i]), "long": _r(z_long[i])},
            "pitch_range_st": _r(movement[i][0]), "pitch_rise_st": _r(movement[i][1]),
            "quiet": loud[i] is not None and loud[i] <= QUIET_DB,
        })

    word_semis = [semis[i] for i in words if semis[i] is not None]
    word_loud = [loud[i] for i in words if loud[i] is not None]
    spread = float(np.percentile(word_semis, 90) - np.percentile(word_semis, 10)) if len(word_semis) >= 5 else None
    third = max(1, len(word_loud) // 3)
    trend = float(np.mean(word_loud[-third:]) - np.mean(word_loud[:third])) if len(word_loud) >= 6 else None
    summary = {
        "median_pitch_hz": _r(base_f0),
        "pitch_range_st": _r(spread),
        "pitch_range_narrow": spread is not None and spread < NARROW_RANGE_ST,
        "loudness_spread_db": _r(float(np.std(word_loud))) if len(word_loud) >= 3 else None,
        "loudness_trend_db": _r(trend),          # last third of words minus first third; negative = fading
        "emphasised_words": sum(1 for w in out if w["emphasis"]),
        "quiet_words": sum(1 for w, t in zip(out, tokens) if w["quiet"] and t["kind"] == "word"),
        "measured_words": sum(1 for i in words if raw[i][0] is not None),
    }
    return {"words": out, "summary": summary}


def measure_bytes(data: bytes, tokens: list) -> Optional[dict]:
    """decode_audio + measure; None (logged) if the audio cannot be decoded or measured."""
    try:
        return measure(decode_audio(data), tokens)
    except Exception as exc:   # prosody is extra information: never fail the transcription over it
        logger.warning("Prosody measurement skipped: %s: %s", type(exc).__name__, exc)
        return None


def _median(values) -> Optional[float]:
    present = [v for v in values if v is not None]
    return float(np.median(present)) if present else None


def _z_for(values: list, indices: list) -> list:
    """Robust z, (x − median) / (1.4826·MAD), of every value against values[indices]. None stays None;
    too few reference values or a flat reference gives zeros."""
    ref = [values[i] for i in indices if values[i] is not None]
    if len(ref) < 3:
        return [None if v is None else 0.0 for v in values]
    med = float(np.median(ref))
    mad = float(np.median(np.abs(np.array(ref) - med))) * 1.4826
    if mad < 1e-9:
        return [None if v is None else 0.0 for v in values]
    return [None if v is None else (v - med) / mad for v in values]


def _letters(text: str) -> str:
    return "".join(ch for ch in text if ch.isalpha())


def _r(value, digits: int = 2):
    return None if value is None else round(float(value), digits)
