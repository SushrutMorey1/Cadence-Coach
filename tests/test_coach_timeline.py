"""
The Coach's measured-delivery pipeline: Nyra client → tokens → loudness/pitch → timeline.
Offline: the HTTP layer is mocked and the audio is synthesised, so nothing is billed.
"""

import io
import json
import math
import pathlib
import struct
import wave

import httpx
import numpy as np
import pytest

from app import config
from app.services import prosody, speech_timeline, speech_tokens, stt, stt_nyra

FIXTURE = json.loads((pathlib.Path(__file__).parent / "fixtures" / "nyra_test_response.json").read_text())


# ── tokens ──────────────────────────────────────────────────────────

def test_nyra_response_maps_to_typed_tokens():
    parsed = speech_tokens.from_nyra(FIXTURE)
    kinds = [(t["text"], t["kind"]) for t in parsed["tokens"]]
    assert kinds == [("I", "repetition"), ("I", "word"), ("want", "word"), ("um", "filler"),
                     ("to", "word"), ("go", "word"), ("home.", "word")]
    assert parsed["typed_by"] == "nyra"
    assert parsed["text"] == "I I want um to go home." and parsed["intended_text"] == "I want to go home."
    assert parsed["tokens"][3]["start"] == pytest.approx(0.89) and parsed["tokens"][3]["intended"] is None


def test_missing_alignment_falls_back_to_word_list_and_repeats():
    response = json.loads(json.dumps(FIXTURE))
    response["alignment"] = None
    parsed = speech_tokens.from_nyra(response)
    assert [t["kind"] for t in parsed["tokens"]] == ["repetition", "word", "word", "filler", "word", "word", "word"]
    assert parsed["typed_by"] == "fallback"


def test_null_alignment_index_on_one_word_gives_mixed():
    response = json.loads(json.dumps(FIXTURE))
    response["verbatim"]["words"][3]["alignment_index"] = None
    parsed = speech_tokens.from_nyra(response)
    assert parsed["tokens"][3]["kind"] == "filler" and parsed["typed_by"] == "mixed"


def test_numbers_written_as_digits_are_not_self_corrections():
    # Seen on a real clip: Nyra types "eleven" → "11" as a correction; the speaker corrected nothing.
    response = {"verbatim": {"text": "in eleven minutes, I mean twelve", "words": [
        {"word": " in", "start": 0, "end": 0.1, "alignment_index": 0},
        {"word": " eleven", "start": 0.2, "end": 0.5, "alignment_index": 1},
        {"word": " minutes,", "start": 0.6, "end": 0.9, "alignment_index": 2},
        {"word": " Tuesday", "start": 1.0, "end": 1.3, "alignment_index": 3}]},
        "alignment": [{"type": "match", "verbatim": "in", "intended": "in"},
                      {"type": "correction", "verbatim": "eleven", "intended": "11"},
                      {"type": "match", "verbatim": "minutes,", "intended": "minutes,"},
                      {"type": "correction", "verbatim": "Tuesday", "intended": "Wednesday"}]}
    kinds = [t["kind"] for t in speech_tokens.from_nyra(response)["tokens"]]
    assert kinds == ["word", "word", "word", "correction"]


def test_bracketed_filler_and_punctuation_are_normalised():
    assert speech_tokens.bare(" [UM]") == "um" and speech_tokens.bare(' "home."') == "home"


def test_whisper_words_map_to_the_same_token_shape_with_fallback_kinds():
    response = {"text": "So, um, we we grew.", "duration": 2.0, "words": [
        {"word": "So,", "start": 0.0, "end": 0.2}, {"word": "um,", "start": 0.3, "end": 0.5},
        {"word": "we", "start": 0.6, "end": 0.7}, {"word": "we", "start": 0.75, "end": 0.85},
        {"word": "grew.", "start": 0.9, "end": 1.2}]}
    parsed = speech_tokens.from_whisper(response)
    assert [t["kind"] for t in parsed["tokens"]] == ["word", "filler", "repetition", "word", "word"]
    assert parsed["typed_by"] == "fallback" and parsed["duration"] == 2.0
    assert speech_timeline.build(parsed["tokens"], None, 2.0)["metrics"]["filler_count"] == 1


def test_filler_spans_point_at_the_filler_in_the_text():
    parsed = speech_tokens.from_nyra(FIXTURE)
    spans = speech_tokens.char_spans(parsed["text"], parsed["tokens"])
    assert [(parsed["text"][s["start"]:s["end"]], s["word"]) for s in spans] == [("um", "um")]


# ── Nyra client ─────────────────────────────────────────────────────

def _client(responses, seen):
    queue = list(responses)

    def handler(request: httpx.Request):
        seen.append(request)
        status, body, headers = queue.pop(0)
        return httpx.Response(status, json=body, headers=headers)
    return httpx.Client(transport=httpx.MockTransport(handler))


def _err(code):
    return {"error": {"message": code, "type": "x", "code": code}}


def test_client_sends_multipart_model_language_and_auth():
    seen = []
    body = stt_nyra.transcribe(b"RIFFfake", "clip.webm", "en", api_key="nl_test_abc",
                               client=_client([(200, FIXTURE, {"x-request-id": "req_1", "x-nyra-cost-usd": "0.000000"})], seen))
    req = seen[0]
    assert req.url.path == "/v1/audio/transcriptions"
    assert req.headers["authorization"] == "Bearer nl_test_abc" and req.headers["idempotency-key"]
    assert req.headers["content-type"].startswith("multipart/form-data; boundary=")
    content = req.content.decode("latin-1")
    assert 'name="model"' in content and "crisperwhisper-v2" in content and 'name="language"' in content
    assert body["_meta"]["request_id"] == "req_1" and body["_meta"]["key_mode"] == "test"


def test_transient_error_retries_once_with_the_same_idempotency_key():
    seen, waits = [], []
    client = _client([(429, _err("rate_limit_exceeded"), {"retry-after": "2"}), (200, FIXTURE, {})], seen)
    body = stt_nyra.transcribe(b"x", "a.wav", api_key="nl_test_k", client=client, sleep=waits.append)
    assert waits == [2.0] and body["_meta"]["attempts"] == 2
    assert seen[0].headers["idempotency-key"] == seen[1].headers["idempotency-key"]


@pytest.mark.parametrize("code", ["insufficient_quota", "spend_cap_reached"])
def test_empty_wallet_is_not_retried(code):
    seen = []
    with pytest.raises(stt_nyra.NyraError) as info:
        stt_nyra.transcribe(b"x", "a.wav", api_key="nl_live_k", client=_client([(429, _err(code), {})], seen),
                            sleep=lambda s: pytest.fail("must not wait"))
    assert len(seen) == 1 and info.value.needs_top_up


def test_long_retry_after_is_not_waited_out():
    seen = []
    with pytest.raises(stt_nyra.NyraError) as info:
        stt_nyra.transcribe(b"x", "a.wav", api_key="k", client=_client(
            [(503, _err("capacity_exceeded"), {"retry-after": "120"})], seen), sleep=lambda s: pytest.fail("waited"))
    assert info.value.code == "capacity_exceeded" and len(seen) == 1


def test_second_transient_error_gives_up():
    seen = []
    client = _client([(503, _err("capacity_exceeded"), {"retry-after": "0"})] * 2, seen)
    with pytest.raises(stt_nyra.NyraError):
        stt_nyra.transcribe(b"x", "a.wav", api_key="k", client=client, sleep=lambda s: None)
    assert len(seen) == 2


def test_no_key_fails_before_any_request(monkeypatch):
    monkeypatch.setattr(config, "NYRA_API_KEY", "")
    monkeypatch.setattr(config, "NYRA_KEY_MODE", "live")
    with pytest.raises(stt_nyra.NyraError) as info:
        stt_nyra.transcribe(b"x", "a.wav", client=_client([], []))
    assert info.value.code == "missing_api_key"


# ── loudness, pitch, emphasis ───────────────────────────────────────

SR = 16_000
WORD_SEC, GAP_SEC = 0.35, 0.15


def _speech_like(words: int, loud_word: int, base_hz=180.0, loud_hz=270.0) -> tuple:
    """Tones standing in for words; one word louder (+12 dB) and higher (+7 semitones)."""
    samples, tokens, t = [], [], 0.0
    for i in range(words):
        hz, amp = (loud_hz, 0.4) if i == loud_word else (base_hz * (1 + 0.02 * (i % 3)), 0.1)
        n = int(WORD_SEC * SR)
        samples.append(amp * np.sin(2 * math.pi * hz * np.arange(n) / SR))
        samples.append(np.zeros(int(GAP_SEC * SR)))
        tokens.append({"text": f"word{i}", "start": round(t, 3), "end": round(t + WORD_SEC, 3), "kind": "word",
                       "intended": f"word{i}"})
        t += WORD_SEC + GAP_SEC
    return np.concatenate(samples).astype(np.float32), tokens


def _wav_bytes(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, s)) * 32000)) for s in samples))
    return buf.getvalue()


def test_louder_higher_word_is_marked_as_emphasis_and_others_are_not():
    samples, tokens = _speech_like(9, loud_word=4)
    result = prosody.measure_bytes(_wav_bytes(samples), tokens)
    words = result["words"]
    assert [i for i, w in enumerate(words) if w["emphasis"]] == [4]
    assert words[4]["loud_db"] == pytest.approx(12, abs=1.5)
    assert words[4]["pitch_st"] == pytest.approx(12 * math.log2(270 / 183.6), abs=0.7)
    assert result["summary"]["emphasised_words"] == 1 and result["summary"]["measured_words"] == 9


def test_quiet_word_is_reported():
    samples, tokens = _speech_like(9, loud_word=-1)
    start = int(tokens[6]["start"] * SR)
    samples[start:start + int(WORD_SEC * SR)] *= 0.25            # −12 dB
    words = prosody.measure_bytes(_wav_bytes(samples), tokens)["words"]
    assert words[6]["quiet"] and not any(w["quiet"] for i, w in enumerate(words) if i != 6)


def test_word_window_over_silence_gives_sane_levels_and_no_emphasis():
    samples, tokens = _speech_like(9, loud_word=-1)
    start = int(tokens[5]["start"] * SR)
    samples[start:start + int(WORD_SEC * SR)] = 0.0              # digital silence, as when timings are off
    words = prosody.measure_bytes(_wav_bytes(samples), tokens)["words"]
    assert all(-60 <= w["loud_db"] <= 60 for w in words)          # no −300 dB artefacts
    assert words[5]["quiet"] and not any(w["emphasis"] for w in words)


def test_browser_webm_opus_decodes():
    av = pytest.importorskip("av")
    samples, _ = _speech_like(3, loud_word=-1)
    buf = io.BytesIO()
    try:
        with av.open(buf, "w", format="webm") as out:
            stream = out.add_stream("libopus", rate=48_000)
            stream.layout = "mono"
            resampled = np.interp(np.arange(0, len(samples), SR / 48_000), np.arange(len(samples)), samples)
            frame = av.AudioFrame.from_ndarray(resampled.astype(np.float32).reshape(1, -1), format="flt", layout="mono")
            frame.sample_rate = 48_000
            for packet in stream.encode(frame):
                out.mux(packet)
            for packet in stream.encode(None):
                out.mux(packet)
    except Exception as exc:  # an av build without the opus encoder
        pytest.skip(f"cannot encode webm/opus here: {exc}")
    decoded = prosody.decode_audio(buf.getvalue())
    assert abs(len(decoded) / SR - len(samples) / SR) < 0.1


def test_undecodable_audio_skips_prosody_instead_of_failing():
    assert prosody.measure_bytes(b"not audio at all", [{"text": "a", "start": 0, "end": 1, "kind": "word"}]) is None


# ── timeline ────────────────────────────────────────────────────────

def _tok(text, start, end, kind="word"):
    return {"text": text, "start": start, "end": end, "kind": kind, "intended": None if kind != "word" else text}


def test_timeline_metrics_pauses_and_rendering():
    tokens = [_tok("So", 0.5, 0.7), _tok("um", 0.8, 1.1, "filler"), _tok("we", 1.2, 1.3), _tok("grew", 1.35, 1.6),
              _tok("revenue", 2.9, 3.4), _tok("by", 3.45, 3.55), _tok("forty", 3.6, 4.0), _tok("percent.", 4.05, 4.5)]
    tl = speech_timeline.build(tokens, None, duration=5.0)
    m = tl["metrics"]
    assert m["filler_count"] == 1 and m["filler_words"] == {"um": 1} and m["word_count"] == 7
    assert m["long_pauses"] == 1 and m["longest_pause_sec"] == pytest.approx(1.3, abs=0.05)
    assert m["think_time_sec"] == 0.5 and m["wpm"] == pytest.approx(7 / 5 * 60)
    assert [e for e in tl["events"] if e["type"] == "pause"][0]["seconds"] == pytest.approx(1.3)
    text = speech_timeline.render_text(tl)
    assert "[0:00.5] So [FILLER um] we grew" in text
    assert "[0:02.9] [PAUSE 1.3s] revenue by forty percent." in text


def test_emphasis_and_fast_line_render():
    tokens = [_tok(f"w{i}", i * 0.2, i * 0.2 + 0.15) for i in range(8)]
    measured = {"words": [{"emphasis": i == 3, "loud_db": 6.2 if i == 3 else 0.0, "pitch_st": 3.1 if i == 3 else 0.0,
                           "quiet": False} for i in range(8)], "summary": None}
    tl = speech_timeline.build(tokens, measured, duration=1.6)
    full = speech_timeline.render_text(tl, validated_only=False)
    assert "*w3*(+6dB +3st)" in full and "{fast" in full      # 8 words in 1.55 s ≈ 310 wpm
    # what the coach receives: emphasis is not validated on conversation, so it is left out
    coach = speech_timeline.render_text(tl)
    assert "*w3*" not in coach and "w3" in coach and "{fast" in coach and "emphasised" not in coach


def test_long_speech_splits_into_lines_at_sentence_ends():
    tokens = [_tok("One.", 0, 0.3), _tok("Two", 0.4, 0.6), _tok("three.", 0.7, 0.9)]
    lines = speech_timeline.build(tokens)["lines"]
    assert [ln["text"] for ln in lines] == ["One.", "Two three."]


# ── long recordings in parallel pieces ──────────────────────────────

def test_cut_points_land_in_the_quiet_moments():
    sr = 16_000
    rng = np.random.default_rng(0)
    speech = lambda sec: 0.2 * rng.standard_normal(int(sec * sr))      # noqa: E731
    gap = lambda sec: np.zeros(int(sec * sr))                           # noqa: E731
    # 20 s speech, 0.6 s silence at 20.0–20.6, 19.4 s speech, 0.6 s silence at 40.0–40.6, 20 s speech
    audio = np.concatenate([speech(20), gap(0.6), speech(19.4), gap(0.6), speech(20)]).astype(np.float32)
    cuts = stt_nyra.cut_points(audio, sr, piece_sec=20)
    assert len(cuts) == 2
    assert 20.0 <= cuts[0] <= 20.6 and 40.0 <= cuts[1] <= 40.6


def test_short_recordings_are_not_cut():
    assert stt_nyra.cut_points(np.zeros(16_000 * 25, dtype=np.float32), 16_000, piece_sec=20) == []


def test_stitch_shifts_times_and_renumbers_alignment():
    half = json.loads(json.dumps(FIXTURE))
    body = stt_nyra.stitch([half, json.loads(json.dumps(FIXTURE))], [0.0, 10.0], 12.0)
    words = body["verbatim"]["words"]
    assert len(words) == 14 and words[7]["start"] == pytest.approx(10.03)
    assert words[7]["alignment_index"] == 7 and len(body["alignment"]) == 14
    parsed = speech_tokens.from_nyra(body)
    assert [t["kind"] for t in parsed["tokens"]].count("filler") == 2 and parsed["typed_by"] == "nyra"
    assert body["verbatim"]["text"] == "I I want um to go home. I I want um to go home."


def test_pieces_are_sent_in_parallel_and_stitched(monkeypatch):
    calls = []

    def fake(data, name, language, **kw):
        calls.append(name)
        return {**json.loads(json.dumps(FIXTURE)), "_meta": {"request_id": name, "cost_usd": "0.001", "seconds": 1.0}}
    monkeypatch.setattr(stt_nyra, "transcribe", fake)
    sr = 16_000
    rng = np.random.default_rng(1)
    audio = np.concatenate([0.2 * rng.standard_normal(sr * 20), np.zeros(sr // 2),
                            0.2 * rng.standard_normal(sr * 20)]).astype(np.float32)
    body = stt_nyra.transcribe_pieces(_wav_bytes(audio), "talk.webm", "en", piece_sec=15, api_key="nl_test_x")
    assert body["_meta"]["pieces"] == len(calls) >= 2
    assert sorted(calls)[0] == "talk_part1.flac" and body["_meta"]["cost_usd"] == f"{0.001 * len(calls):.6f}"


# ── coach prompt v2 (reads the timeline) ────────────────────────────

def test_v2_prompt_differs_from_v1_only_in_the_metrics_paragraph():
    from app.prompts import coach as c
    assert c.COACH_SYSTEM_PROMPT.replace(c._V1_METRICS_PARAGRAPH, "X") == \
        c.COACH_SYSTEM_PROMPT_V2.replace(c._V2_METRICS_PARAGRAPH, "X")
    assert "NOT measured" in c.COACH_SYSTEM_PROMPT_V2 and "NOT measured" not in c.COACH_SYSTEM_PROMPT


def test_v2_receives_the_timeline_and_v1_does_not():
    from app.prompts import coach as c
    metrics = {"wpm": 150, "wpm_rating": "optimal", "filler_count": 2, "filler_rate_pct": 2.0,
               "disfluencies": {"cutoff": 1, "filler": 2}, "timeline_text": "[0:01.0] So [FILLER um] we grew"}
    assert "[FILLER um]" not in c.describe_speech_metrics(metrics)
    v2 = c.describe_speech_metrics_v2(metrics)
    assert "[FILLER um]" in v2 and "1 cut-off words" in v2
    rendered = c.coach_prompt_v2.invoke({"user_text": "So um we grew", "context": "-", "speech_metrics": v2})
    assert "{fast n wpm}" in rendered.to_messages()[0].content      # braces survive the template


def test_coach_prompt_switch(monkeypatch):
    from app.prompts import coach as c
    assert c.coach_prompt_for("v1")[0] is c.coach_prompt and c.coach_prompt_for("v2")[0] is c.coach_prompt_v2


def test_whole_file_default_sends_wav_as_flac_and_compressed_as_is(monkeypatch):
    sent = []
    monkeypatch.setattr(stt_nyra, "transcribe", lambda data, name, language, **kw:
                        sent.append((data[:4], name)) or {**json.loads(json.dumps(FIXTURE)), "_meta": {}})
    samples, _ = _speech_like(3, loud_word=-1)
    body = stt_nyra.transcribe_pieces(_wav_bytes(samples), "talk.wav", "en", api_key="nl_test_x")
    assert sent[-1] == (b"fLaC", "talk.flac") and body["_meta"]["pieces"] == 1
    stt_nyra.transcribe_pieces(b"\x1aE\xdf\xa3webm", "rec.webm", "en", api_key="nl_test_x")
    assert sent[-1] == (b"\x1aE\xdf\xa3", "rec.webm")


# ── provider switch ─────────────────────────────────────────────────

def test_stt_provider_nyra_returns_the_whisper_shape_plus_the_timeline(monkeypatch):
    monkeypatch.setattr(config, "STT_PROVIDER", "nyra")
    monkeypatch.setattr(stt_nyra, "transcribe", lambda *a, **k: {**json.loads(json.dumps(FIXTURE)),
                                                                  "_meta": {"request_id": "req_x", "cost_usd": "0"}})
    samples, _ = _speech_like(7, loud_word=-1)
    result = stt.transcribe_audio(_wav_bytes(samples), "clip.wav")
    assert result["success"] and result["provider"] == "nyra"
    for key in ("text", "wpm", "wpm_rating", "filler_count", "filler_rate_pct", "filler_words", "filler_spans",
                "repeated_words", "long_pauses", "longest_pause_sec", "fastest_stretch", "segments", "duration_sec"):
        assert key in result
    assert result["filler_count"] == 1 and result["repeated_words"] == 1
    assert result["timeline_text"].startswith("Duration") and "[FILLER um]" in result["timeline_text"]
    assert result["nyra"]["request_id"] == "req_x"


def test_empty_wallet_message_is_plain(monkeypatch):
    monkeypatch.setattr(config, "STT_PROVIDER", "nyra")

    def broke(*a, **k):
        raise stt_nyra.NyraError("no money", code="insufficient_quota", status=429)
    monkeypatch.setattr(stt_nyra, "transcribe", broke)
    result = stt.transcribe_audio(b"x", "a.wav")
    assert not result["success"] and "top-up" in result["message"]


def test_whisper_stays_the_default():
    assert config.STT_PROVIDER == "whisper"
