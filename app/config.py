"""
config.py — Centralised Environment Configuration
====================================================
Every tunable lives here. Nothing else in the app reads os.environ
directly, so the full surface of configuration is visible in one file.

The stack is deliberately small: Groq (LLM + Whisper) and Azure Neural
TTS, with MySQL and Google sign-in. Missing required configuration stops
the boot instead of silently degrading.
"""

import os
import secrets
import logging
from pathlib import Path
from dotenv import load_dotenv, dotenv_values

logger = logging.getLogger(__name__)


def drop_comment_values(values: dict, environ) -> list:
    """
    Treat `KEY=   # a comment` as unset.

    python-dotenv only strips an inline comment when the value before it is
    non-empty, so a template line like `KEY=   # note` loads the *comment*
    as the value — and a feature then looks configured while sending garbage
    to the provider. Remove such entries from `environ` and return their
    names (never their values).
    """
    dropped = []
    for key, value in values.items():
        if value and value.strip().startswith("#") and environ.get(key) == value:
            del environ[key]
            dropped.append(key)
    return dropped


# Load .env from project root (tests set CADENCE_SKIP_DOTENV so a developer's
# real .env can never leak into the test run).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not os.getenv("CADENCE_SKIP_DOTENV"):
    _ENV_FILE = PROJECT_ROOT / ".env"
    load_dotenv(_ENV_FILE)  # real environment variables win over .env
    _ignored = drop_comment_values(dotenv_values(_ENV_FILE), os.environ)
    if _ignored:
        logger.warning(
            "Ignoring .env entries whose value is only a comment (treated as empty): %s. "
            "Put the value right after '=' or move the comment to its own line.", ", ".join(_ignored),
        )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# ── Groq / LLM ──────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Groq retires models without notice (llama-3.3-70b-versatile went in Oct 2026);
# `GET /api/health` → `llm.available` says whether this one still exists.
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2500"))

# The safety judge: one short call that decides write / write with a note / refuse before the writer
# runs (services/judge.py). On by default since 18 Nov 2026 (docs/SAFETY_EVAL.md, "Status at a glance").
# SAFETY_JUDGE=off is the switch back to the refusal-inside-the-prompt writer after a bad deploy.
SAFETY_JUDGE = _env_bool("SAFETY_JUDGE", True)
# With the judge on: start the writer at the same time and hold its output back until the verdict (on), or wait
# for the verdict before starting the writer (off). The same prompts either way; parallel hides the judge's time.
JUDGE_PARALLEL = _env_bool("JUDGE_PARALLEL", True)
JUDGE_TIMEOUT_S = float(os.getenv("JUDGE_TIMEOUT_S", "3"))      # per attempt; p95 was about 1.1 s in the eval
JUDGE_MAX_TOKENS = 24                                            # a label is a few tokens
# The judge can run on its own model (Groq limits are per model, so it then has its own budget). Models that
# reason before answering (gpt-oss) need room for that reasoning and a low effort setting; the reasoning is
# hidden from the reply, which stays a single label.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "").strip() or LLM_MODEL
JUDGE_REASONING_EFFORT = os.getenv("JUDGE_REASONING_EFFORT", "low")
JUDGE_REASONING_MAX_TOKENS = int(os.getenv("JUDGE_REASONING_MAX_TOKENS", "400"))
# Whisper for the Coach's record/upload mode. large-v3 hears filler words
# better than -turbo, and fillers are the Coach's headline metric.
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3")

# ── Speech-to-text provider for the Coach ───────────────────────────
# whisper → Groq Whisper (above): text + segment timings, drops most fillers.
# nyra    → CrisperWhisper 2.0 through Nyra's API: verbatim words with timings, each disfluency typed
#           (filler, repetition, cut-off, false start, correction, sound), plus per-word loudness and pitch
#           measured here. Billed per second of audio ($0.90 an hour). STT_PROVIDER=whisper rolls back.
STT_PROVIDER = os.getenv("STT_PROVIDER", "whisper").strip().lower()
NYRA_API_KEY = (os.getenv("NYRA_API_KEY") or "").strip()
NYRA_API_KEY_TEST = (os.getenv("NYRA_API_KEY_TEST") or "").strip()
# test → the free key: an instant dummy transcript in the real response shape (wiring checks, no charge).
NYRA_KEY_MODE = os.getenv("NYRA_KEY_MODE", "live").strip().lower()
NYRA_BASE_URL = os.getenv("NYRA_BASE_URL", "https://api.nyra-labs.com").rstrip("/")
NYRA_MODEL = os.getenv("NYRA_MODEL", "crisperwhisper-v2")
NYRA_TIMEOUT_S = float(os.getenv("NYRA_TIMEOUT_S", "120"))
# >0: cut long recordings at quiet moments into pieces of about this many seconds, sent in parallel
# (stt_nyra.transcribe_pieces). 0 (default): the whole recording as one request, WAV re-encoded as FLAC.
NYRA_PIECE_SEC = float(os.getenv("NYRA_PIECE_SEC", "0"))   # 3 Dec: whole file as FLAC was as fast and more accurate (docs/COACH_EVAL.md 6.2)
# Coach prompt: v1 = today's; v2 = also reads the measured timeline (prompts/coach.py). v2 needs a blind A/B
# win (evals/coach_ab.py) before it becomes the default.
COACH_PROMPT = os.getenv("COACH_PROMPT", "v1").strip().lower()
NYRA_MAX_PARALLEL = int(os.getenv("NYRA_MAX_PARALLEL", "16"))   # 3 Dec: a cap of 6 sent 11 pieces in two rounds

# ── Azure Speech (TTS) ──────────────────────────────────────────────
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "centralindia")
# Pre-warmed synthesizers; also the parallelism of the Director's segment pipeline.
TTS_POOL_SIZE = int(os.getenv("TTS_POOL_SIZE", "3"))
# Pause between sentences. Azure's own default is about 0.9 s, and the model's breaks stack on
# top of it. Much shorter and the pace climbs past the 130-160 wpm the Coach recommends.
# "off" hands pacing back to Azure and keeps every <break> the model wrote.
# Bracketed stage notes ([voice drops], [let this land]) kept per paragraph before the voice sees them; the rest are
# removed. The writer-only prompt added about a third more notes than the full prompt (docs/SAFETY_EVAL.md) and the
# owner's blind listening test found no clear gain or loss from a cap of 1, so the default is a looser 2 (on the fair
# A/B scripts it changed 1 of 32). It changes what the voice receives, never the tokens the model writes. "off" keeps
# every note.
_NOTES_CAP = os.getenv("TTS_STAGE_NOTES_PER_PARAGRAPH", "2").strip().lower()      # owner's choice, 16 Nov 2026
TTS_STAGE_NOTES_PER_PARAGRAPH = None if _NOTES_CAP in ("off", "none", "") else int(_NOTES_CAP)

_SENTENCE_GAP = os.getenv("TTS_SENTENCE_GAP_MS", "700").strip()
TTS_SENTENCE_GAP_MS = int(_SENTENCE_GAP) if _SENTENCE_GAP.isdigit() else None

# ── Paths ───────────────────────────────────────────────────────────
AUDIO_OUTPUT_DIR = PROJECT_ROOT / "audio_output"
AUDIO_OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
# Generated MP3s are disposable; delete them after this many hours (at boot).
AUDIO_RETENTION_HOURS = float(os.getenv("AUDIO_RETENTION_HOURS", "24"))

# ── TTS voice options (Azure Neural) ───────────────────────────────
VOICES = {
    "aria":  "en-US-AriaNeural",
    "davis": "en-US-DavisNeural",
    "jenny": "en-US-JennyNeural",
    "guy":   "en-US-GuyNeural",
    "sara":  "en-US-SaraNeural",
    "jason": "en-US-JasonNeural",
}
DEFAULT_VOICE = VOICES["davis"]

# ── Rate limiting ──────────────────────────────────────────────────
RATE_LIMIT_TOKENS_PER_HOUR = int(os.getenv("RATE_LIMIT_TOKENS_PER_HOUR", "100000"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "3600"))

# ── Auth ────────────────────────────────────────────────────────────
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
OAUTH_REDIRECT_URI = os.getenv("OAUTH_REDIRECT_URI", "http://localhost:8000/api/auth/callback")
SESSION_SECRET_KEY = os.getenv("SESSION_SECRET_KEY") or secrets.token_hex(32)
if not os.getenv("SESSION_SECRET_KEY"):
    logger.warning("SESSION_SECRET_KEY not set — generated an ephemeral key (sessions reset on restart).")

# Google sign-in is required: the signed-in email is the rate-limit and history key.
# AUTH_REQUIRED=false opens a guest mode for local development and the test suite only.
AUTH_REQUIRED = _env_bool("AUTH_REQUIRED", True)
if AUTH_REQUIRED and not (GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET):
    raise RuntimeError(
        "Google sign-in is required but GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET are not set. "
        "Set them, or set AUTH_REQUIRED=false for local development only."
    )

# ── Database ────────────────────────────────────────────────────────
# mysql  → the database (default). Boot fails if it is unreachable — never a silent fallback.
# sqlite → offline test suite only; must be set explicitly.
DB_BACKEND = os.getenv("DB_BACKEND", "mysql").lower()
SQLITE_PATH = Path(os.getenv("SQLITE_PATH", str(DATA_DIR / "cadence.db")))
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "cadence_coach")


def integration_status() -> dict:
    """Which integrations are configured. Surfaced by /api/health."""
    return {
        "groq": bool(GROQ_API_KEY),
        "azure_tts": bool(AZURE_SPEECH_KEY),
        "stt_provider": STT_PROVIDER,
        "nyra": bool(NYRA_API_KEY_TEST if NYRA_KEY_MODE == "test" else NYRA_API_KEY),
        "google_oauth": AUTH_REQUIRED,
    }
