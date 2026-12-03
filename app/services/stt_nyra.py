"""
stt_nyra.py — Nyra's CrisperWhisper 2.0 transcription API
============================================================
One POST per recording: `/v1/audio/transcriptions` returns a verbatim track
(fillers, repetitions, cut-offs kept), an intended track (the fluent version),
word timings for both, and an `alignment` that types every disfluency.

Billing is per second of audio ($0.90 an hour), so the client is careful:
  • every request carries an Idempotency-Key, and a retry reuses it, so a
    retried request is never charged twice;
  • it retries once, and only on the two codes the API says are transient
    (`rate_limit_exceeded`, `capacity_exceeded`), after `retry-after`;
  • `insufficient_quota` and `spend_cap_reached` stop at once: retrying
    cannot help, the wallet needs a top-up.
Branch on the error `code`, never the status: 429 means both "slow down"
and "top up".
"""

import logging
import time
import uuid
from typing import Optional

import httpx

from app import config

logger = logging.getLogger(__name__)

TRANSIENT_CODES = {"rate_limit_exceeded", "capacity_exceeded"}
MAX_RETRY_WAIT_S = 15.0           # a longer retry-after is returned to the caller instead of waited out


class NyraError(Exception):
    """A non-2xx answer from Nyra, carrying its error `code` (or a local one)."""

    def __init__(self, message: str, code: str = "unknown", status: Optional[int] = None,
                 request_id: Optional[str] = None):
        super().__init__(message)
        self.code, self.status, self.request_id = code, status, request_id

    @property
    def needs_top_up(self) -> bool:
        return self.code in ("insufficient_quota", "spend_cap_reached")


def active_key() -> str:
    """The key for NYRA_KEY_MODE: `test` is free (dummy transcript), `live` is billed."""
    return config.NYRA_API_KEY_TEST if config.NYRA_KEY_MODE == "test" else config.NYRA_API_KEY


def _error_from(response: httpx.Response) -> NyraError:
    try:
        err = response.json().get("error") or {}
    except ValueError:
        err = {}
    return NyraError(err.get("message") or f"Nyra answered HTTP {response.status_code}.",
                     code=err.get("code") or f"http_{response.status_code}", status=response.status_code,
                     request_id=response.headers.get("x-request-id"))


def _retry_after(response: httpx.Response) -> float:
    try:
        return max(0.0, float(response.headers.get("retry-after", "1")))
    except ValueError:
        return 1.0


def transcribe(file_bytes: bytes, filename: str, language: Optional[str] = "en", *,
               api_key: Optional[str] = None, client: Optional[httpx.Client] = None,
               sleep=time.sleep) -> dict:
    """
    Transcribe one recording. Returns Nyra's JSON body plus a `_meta` dict
    (request id, billed cost, attempts, network seconds). Raises NyraError.
    """
    key = api_key if api_key is not None else active_key()
    if not key:
        raise NyraError(f"No Nyra key configured for NYRA_KEY_MODE={config.NYRA_KEY_MODE}.", code="missing_api_key")

    data = {"model": config.NYRA_MODEL}
    if language:
        data["language"] = language
    headers = {"Authorization": f"Bearer {key}", "Idempotency-Key": str(uuid.uuid4())}
    url = f"{config.NYRA_BASE_URL}/v1/audio/transcriptions"
    own_client = client is None
    http = client or httpx.Client(timeout=config.NYRA_TIMEOUT_S)
    started = time.perf_counter()
    try:
        for attempt in (1, 2):
            try:
                response = http.post(url, headers=headers, data=data,
                                     files={"file": (filename or "audio", file_bytes, "application/octet-stream")})
            except httpx.TransportError as exc:
                # Same Idempotency-Key, so if the first request did complete server-side, the retry replays it free.
                if attempt == 1:
                    logger.warning("Nyra transport error (%s); retrying once with the same idempotency key.", exc)
                    continue
                raise NyraError(f"Could not reach Nyra: {exc}", code="network_error") from exc

            if response.status_code < 300:
                body = response.json()
                body["_meta"] = {
                    "request_id": response.headers.get("x-request-id"),
                    "cost_usd": response.headers.get("x-nyra-cost-usd"),
                    "audio_ms": response.headers.get("x-nyra-audio-duration-ms"),
                    "replayed": response.headers.get("x-nyra-idempotent-replay") == "true",
                    "attempts": attempt,
                    "seconds": round(time.perf_counter() - started, 3),
                    "key_mode": "test" if key.startswith("nl_test_") else "live",
                }
                return body

            error = _error_from(response)
            wait = _retry_after(response)
            if attempt == 1 and error.code in TRANSIENT_CODES and wait <= MAX_RETRY_WAIT_S:
                logger.warning("Nyra %s; retrying once in %.1fs.", error.code, wait)
                sleep(wait)
                continue
            raise error
        raise NyraError("Nyra request failed after a retry.", code="network_error")
    finally:
        if own_client:
            http.close()


# ── long recordings: cut at quiet moments, transcribe the pieces in parallel ──
# Nyra's time per request is roughly a fixed overhead plus a share per second of audio (measured 26 Nov:
# 3-min clips took 15–22 s, 4-s sentences ~3 s), so pieces sent at once finish far sooner than one long file.

QUIET_WINDOW_SEC = 0.3           # cut in the middle of the quietest stretch this long
FRAME_SEC = 0.01


def cut_points(samples, sample_rate: int, piece_sec: float) -> list:
    """
    Times (s) to cut at: near every piece_sec mark, the middle of the quietest QUIET_WINDOW_SEC within
    ±25% of the mark. No loudness threshold, so it adapts to any microphone; words are rarely split.
    """
    import numpy as np

    total = len(samples) / sample_rate
    if piece_sec <= 0 or total < 1.5 * piece_sec:
        return []
    hop = int(FRAME_SEC * sample_rate)
    n = len(samples) // hop
    frames = samples[: n * hop].reshape(n, hop).astype(np.float64)
    level = 10 * np.log10(np.maximum(np.mean(frames ** 2, axis=1), 1e-12))
    win = max(1, int(QUIET_WINDOW_SEC / FRAME_SEC))
    smooth = np.convolve(level, np.ones(win) / win, mode="same")
    cuts, last = [], 0.0
    mark = piece_sec
    while total - mark > 0.5 * piece_sec:
        lo = max(last + 0.5 * piece_sec, mark - 0.25 * piece_sec)
        hi = min(total - 0.5 * piece_sec, mark + 0.25 * piece_sec)
        if hi <= lo:
            break
        a, b = int(lo / FRAME_SEC), int(hi / FRAME_SEC)
        best = a + int(np.argmin(smooth[a:b]))
        cut = round(best * FRAME_SEC, 2)
        cuts.append(cut)
        last = cut
        mark = cut + piece_sec
    return cuts


def _flac(samples, sample_rate: int) -> bytes:
    """Lossless and ~4.5x smaller than WAV: a 45 s piece is 0.31 MB instead of 1.44 MB (measured 3 Dec with the
    test key: 4.7 s per request instead of 6.7-12.9 s, the difference being upload time from India)."""
    import io

    import av
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).reshape(1, -1)
    buf = io.BytesIO()
    with av.open(buf, "w", format="flac") as out:
        stream = out.add_stream("flac", rate=sample_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def compact_upload(file_bytes: bytes, filename: str) -> tuple:
    """
    Uncompressed WAV is re-encoded as FLAC (lossless, ~4.5x smaller) before upload: on 3 Dec the same 3-min clip
    took ~12 s as FLAC against 19.5 s as WAV (26 Nov), the difference being upload time. Compressed formats
    (the browser's webm/opus, mp3, m4a, flac, ogg) go as they are. Anything not decodable goes as it is.
    """
    if file_bytes[:4] != b"RIFF":
        return file_bytes, filename
    try:
        from app.services.prosody import SAMPLE_RATE, decode_audio

        return _flac(decode_audio(file_bytes), SAMPLE_RATE), (filename or "audio").rsplit(".", 1)[0] + ".flac"
    except Exception as exc:
        logger.warning("Could not re-encode WAV as FLAC (%s); sending it as it is.", exc)
        return file_bytes, filename


def _wav(samples, sample_rate: int) -> bytes:
    import io
    import wave

    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def stitch(parts: list, offsets: list, total_sec: float) -> dict:
    """Join per-piece Nyra responses into one, as if the whole recording had been sent: word times shifted,
    alignment entries renumbered. A piece without an alignment keeps its words, with no alignment index."""
    words_v, words_i, alignment, texts_v, texts_i = [], [], [], [], []
    for body, offset in zip(parts, offsets):
        base = len(alignment)
        own = body.get("alignment") if isinstance(body.get("alignment"), list) else None
        for track, sink in (("verbatim", words_v), ("intended", words_i)):
            for w in (body.get(track) or {}).get("words") or []:
                idx = w.get("alignment_index")
                sink.append({**w, "start": round(float(w.get("start") or 0) + offset, 3),
                             "end": round(float(w.get("end") or 0) + offset, 3),
                             "alignment_index": (idx + base) if own is not None and isinstance(idx, int) else None})
        alignment.extend(own or [])
        texts_v.append(((body.get("verbatim") or {}).get("text") or "").strip())
        texts_i.append(((body.get("intended") or {}).get("text") or "").strip())
    return {
        "language": next((b.get("language") for b in parts if b.get("language")), None),
        "duration": round(total_sec, 3),
        "verbatim": {"text": " ".join(t for t in texts_v if t), "words": words_v},
        "intended": {"text": " ".join(t for t in texts_i if t), "words": words_i},
        "alignment": alignment,
    }


def transcribe_pieces(file_bytes: bytes, filename: str, language: Optional[str] = "en", *,
                      piece_sec: Optional[float] = None, api_key: Optional[str] = None,
                      max_parallel: Optional[int] = None) -> dict:
    """
    transcribe(), but a long recording is cut at quiet moments into ~piece_sec pieces that go to Nyra at
    the same time. Returns the same shape as transcribe(), with `_meta` describing every piece.
    """
    from concurrent.futures import ThreadPoolExecutor

    from app.services.prosody import SAMPLE_RATE, decode_audio

    piece_sec = config.NYRA_PIECE_SEC if piece_sec is None else piece_sec
    started = time.perf_counter()
    try:
        samples = decode_audio(file_bytes) if piece_sec > 0 else None
    except Exception as exc:          # not decodable here: let Nyra judge the file as a whole
        logger.warning("Could not decode audio for splitting (%s); sending it whole.", exc)
        samples = None
    total = len(samples) / SAMPLE_RATE if samples is not None else 0.0
    cuts = cut_points(samples, SAMPLE_RATE, piece_sec) if samples is not None else []
    if not cuts:
        data, name = compact_upload(file_bytes, filename)
        body = transcribe(data, name, language, api_key=api_key)
        body["_meta"]["pieces"] = 1
        body["_meta"]["upload_bytes"] = len(data)
        return body
    bounds = [0.0, *cuts, total]
    pieces = [_flac(samples[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)], SAMPLE_RATE) for a, b in zip(bounds, bounds[1:])]
    stem = (filename or "audio").rsplit(".", 1)[0]
    workers = max(1, min(len(pieces), max_parallel or config.NYRA_MAX_PARALLEL))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(transcribe, p, f"{stem}_part{k + 1}.flac", language, api_key=api_key)
                   for k, p in enumerate(pieces)]
        parts = [f.result() for f in futures]            # the first NyraError is raised here
    metas = [p.pop("_meta", {}) for p in parts]
    body = stitch(parts, bounds[:-1], total)
    body["_meta"] = {
        "pieces": len(pieces), "cuts_sec": cuts,
        "request_ids": [m.get("request_id") for m in metas],
        "cost_usd": f"{sum(float(m.get('cost_usd') or 0) for m in metas):.6f}",
        "seconds": round(time.perf_counter() - started, 3),
        "piece_seconds": [m.get("seconds") for m in metas],
        "attempts": max((m.get("attempts") or 1) for m in metas),
        "key_mode": metas[0].get("key_mode") if metas else None,
        "request_id": metas[0].get("request_id") if metas else None,
    }
    return body
