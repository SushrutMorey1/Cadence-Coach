"""
The Coach's evaluation tooling: AMI label parsing, position-matched scoring, the emphasis rule.
Offline; no downloads.
"""

import struct

import pytest

from evals import coach_data, coach_score


AMI_XML = b"""<?xml version="1.0"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/">
 <w nite:id="a1" starttime="1.0" endtime="1.2">So</w>
 <w nite:id="a2" starttime="1.3" endtime="1.6">Um</w>
 <w nite:id="a3" starttime="1.7" endtime="1.8">the</w>
 <w nite:id="a4" starttime="1.85" endtime="1.95">the</w>
 <w nite:id="a5" starttime="2.0" endtime="2.2" trunc="true">re</w>
 <disfmarker nite:id="a6" starttime="2.2" endtime="2.2"/>
 <w nite:id="a7" starttime="2.3" endtime="2.7">remote</w>
 <w nite:id="a8" starttime="2.7" endtime="2.7" punc="true">.</w>
 <vocalsound nite:id="a9" starttime="4.0" endtime="4.5" type="laugh"/>
 <w nite:id="a10" starttime="5.0" endtime="5.2">Mm-hmm</w>
</nite:root>"""


def test_ami_words_become_typed_tokens():
    tokens = coach_data._ami_tokens(AMI_XML)
    assert [(t["text"], t["kind"]) for t in tokens] == [
        ("So", "word"), ("Um", "filler"), ("the", "repetition"), ("the", "word"), ("re", "cutoff"),
        ("", "interruption"), ("remote.", "word"), ("[laugh]", "sound"), ("Mm-hmm", "backchannel")]


def test_phrase_repeats_mark_the_earlier_copy():
    # Seen in AMI: "I hate I hate looking" and "if it's really, if it's really" are repeats too.
    words = "so I hate I hate looking at the the menu".split()
    spoken = [{"text": w, "start": i * 0.3, "end": i * 0.3 + 0.2, "kind": "word"} for i, w in enumerate(words)]
    coach_data.mark_repeats(spoken)
    assert [t["text"] for t in spoken if t["kind"] == "repetition"] == ["I", "hate", "the"]


def test_wav_layout_finds_the_data_chunk():
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    header = b"RIFF" + struct.pack("<I", 100) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt \
        + b"LIST" + struct.pack("<I", 4) + b"abcd" + b"data" + struct.pack("<I", 1000)
    layout = coach_data._wav_layout(header)
    assert layout["rate"] == 16000 and layout["align"] == 2 and layout["data_offset"] == len(header)


def test_best_window_picks_the_densest_stretch():
    tokens = [{"start": s, "end": s + 0.2, "kind": "word", "text": "w"} for s in (0, 50, 100, 101, 102, 103)]
    t0, t1 = coach_data._best_window(tokens, 10)
    assert t0 == pytest.approx(99.7) and t1 <= t0 + 10


def test_stresstest_split_keeps_a_sentence_on_one_side():
    assert coach_data.split_for("sentence-7") == coach_data.split_for("sentence-7")
    sides = {coach_data.split_for(f"s{i}") for i in range(40)}
    assert sides == {"train", "test"}


def test_matching_is_one_to_one_and_by_position():
    ref = [(1.0, 1.2), (5.0, 5.3)]
    hyp = [(1.1, 1.3), (1.15, 1.25), (9.0, 9.2)]        # two near the first label, none near the second
    m = coach_score.match(ref, hyp)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 1)
    assert m["missed"] == [(5.0, 5.3)]


def test_far_away_event_does_not_count_even_if_the_totals_agree():
    m = coach_score.match([(1.0, 1.2)], [(4.0, 4.2)])
    assert (m["tp"], m["fp"], m["fn"]) == (0, 1, 1)      # counts would say 1 vs 1 — a perfect score


def test_prf():
    assert coach_score.prf(3, 1, 1) == pytest.approx((0.75, 0.75, 0.75))
    assert coach_score.prf(0, 0, 0) == (None, None, None)


def test_pauses_ignore_zero_length_markers_and_overlaps():
    toks = [{"start": 0, "end": 1, "kind": "word"}, {"start": 0.5, "end": 1.5, "kind": "sound"},
            {"start": 2.0, "end": 2.0, "kind": "interruption"}, {"start": 3.0, "end": 3.5, "kind": "word"}]
    assert coach_score.pauses(toks) == [(1.5, 3.0)]


def test_pace_counts_spoken_words_per_window():
    toks = [{"start": i * 0.5, "end": i * 0.5 + 0.3, "kind": "word"} for i in range(40)]
    p = coach_score.pace(toks, ("word",), duration=30)
    assert p["windows"] == [80.0] and p["wpm"] == pytest.approx(40 / 19.8 * 60, rel=0.01)


def test_score_clip_end_to_end():
    ref = {"duration": 10, "tokens": [
        {"start": 0.0, "end": 0.3, "kind": "word"}, {"start": 0.4, "end": 0.7, "kind": "filler"},
        {"start": 2.0, "end": 2.3, "kind": "word"}]}
    hyp = [{"start": 0.05, "end": 0.3, "kind": "word"}, {"start": 0.45, "end": 0.7, "kind": "filler"},
           {"start": 2.0, "end": 2.3, "kind": "word"}]
    s = coach_score.score_clip(ref, hyp)
    assert s["filler"]["tp"] == 1 and s["pause"]["tp"] == 1 and s["repetition"]["fn"] == 0


def test_acoustic_pauses_find_real_silence_and_ignore_blips():
    import numpy as np
    sr = 16_000
    speech = 0.2 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)          # 1 s of "speech"
    silence = np.zeros(sr)                                                  # 1 s of silence
    click = np.zeros(sr)
    click[8000:8320] = 0.2                                                  # a 20 ms click inside it
    audio = np.concatenate([speech, silence, speech, click, speech, 0.2 * speech[: sr // 3]]).astype(np.float32)
    levels = coach_score.level_db(audio, sr)
    words = [{"start": 0.0, "end": 1.0, "kind": "word"}, {"start": 2.0, "end": 3.0, "kind": "word"},
             {"start": 4.0, "end": 5.0, "kind": "word"}]
    lvl = coach_score.speech_level(levels, words)
    found = coach_score.acoustic_pauses(levels, lvl - 20, span=(0.0, 5.33))
    assert len(found) == 2                                                  # the click did not split the second silence
    assert found[0] == pytest.approx((1.0, 2.0), abs=0.05) and found[1] == pytest.approx((3.0, 4.0), abs=0.05)
    # the quieter last third (-14 dB) is speech, not a pause, at a 20 dB margin; and it is too short anyway
    assert all(p[0] < 5.0 for p in found)


def test_emphasis_rule_weights_and_loudness_floor():
    params = {"w_loud": 1.0, "w_pitch": 0.5, "w_long": 0.0, "threshold": 2.0, "min_loud_db": 0.0}
    assert coach_score.predict({"z": {"loud": 1.5, "pitch": 1.2, "long": 9}, "loud_db": 3.0}, params)
    assert not coach_score.predict({"z": {"loud": 1.5, "pitch": 1.2, "long": 9}, "loud_db": -1.0}, params)
    assert not coach_score.predict({"z": {"loud": 0.5, "pitch": 1.0, "long": 9}, "loud_db": 3.0}, params)
