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
