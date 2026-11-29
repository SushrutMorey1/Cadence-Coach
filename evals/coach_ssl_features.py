"""
coach_ssl_features.py — Pretrained speech features per word (WavLM Base+), computed once and cached
======================================================================================================
WavLM Base+ (Microsoft, 95M parameters, pretrained on ~94k hours of speech) turns
audio into a 768-number vector every 20 ms. Different layers carry different
information; prosody tends to sit in the middle ones, so a few layers are kept and
the choice is left to cross-validation in coach_emphasis_model.py.

For every non-pause event in the Nyra transcript of each clip (the same event list
coach_emphasis_model.features_for uses), the frames inside the word's time window
are averaged, per kept layer. Saved as evals/out/coach_data/ssl/<set>/<clip>.npz:
    layer_<L>: (n_events, 768) float16, starts: (n_events,) seconds

    python -m evals.coach_ssl_features            # StressTest + AMI; skips clips already done

CPU only. Long AMI clips are processed in 20 s windows with 2 s of context each side.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services import prosody  # noqa: E402
from evals import coach_stt  # noqa: E402

MODEL_ID = "microsoft/wavlm-base-plus"
LAYERS = (3, 6, 9, 12)
FRAME_SEC = 0.02
WINDOW_SEC, CONTEXT_SEC = 20.0, 2.0
DATA = ROOT / "evals" / "out" / "coach_data"
OUT = DATA / "ssl"


def _frames(model, extractor, samples: np.ndarray) -> dict:
    """Hidden states for the kept layers over the whole clip: {layer: (n_frames, 768)}, 20 ms per frame."""
    import torch

    sr = prosody.SAMPLE_RATE
    total = len(samples) / sr
    pieces = {L: [] for L in LAYERS}
    start = 0.0
    while start < total:
        lo = max(0.0, start - CONTEXT_SEC)
        hi = min(total, start + WINDOW_SEC + CONTEXT_SEC)
        chunk = samples[int(lo * sr): int(hi * sr)]
        inputs = extractor(chunk, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**inputs, output_hidden_states=True).hidden_states
        n = hidden[0].shape[1]
        first = int(round((start - lo) / FRAME_SEC))
        last = min(n, first + int(round(min(WINDOW_SEC, total - start) / FRAME_SEC)))
        for L in LAYERS:
            pieces[L].append(hidden[L][0, first:last].numpy())
        start += WINDOW_SEC
    return {L: np.concatenate(pieces[L]) for L in LAYERS}


def _pool(frames: dict, events: list) -> dict:
    out = {}
    for L, f in frames.items():
        rows = []
        for e in events:
            a = int(e["start"] / FRAME_SEC)
            b = max(a + 1, int(np.ceil(e["end"] / FRAME_SEC)))
            seg = f[min(a, len(f) - 1): min(b, len(f))]
            rows.append(seg.mean(axis=0) if len(seg) else f[min(a, len(f) - 1)])
        out[f"layer_{L}"] = np.array(rows, dtype=np.float16)
    out["starts"] = np.array([e["start"] for e in events], dtype=np.float32)
    return out


def main() -> int:
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel

    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"Loading {MODEL_ID} (first run downloads ~380 MB) ...", flush=True)
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = WavLMModel.from_pretrained(MODEL_ID).eval()
    jobs = []
    for name in ("stresstest", "ami"):
        folder = DATA / name
        for clip in sorted(p for p in folder.glob("*") if p.suffix.lower() in coach_stt.AUDIO):
            jobs.append((name, clip))
    done = 0
    started = time.perf_counter()
    audio_sec = 0.0
    for name, clip in jobs:
        target = OUT / name / f"{clip.stem}.npz"
        if target.exists():
            done += 1
            continue
        result = coach_stt.analyse("nyra-live", clip)
        if result is None:
            print(f"  {clip.name}: no Nyra transcript, skipped", flush=True)
            continue
        events = [e for e in result[1]["events"] if e["type"] != "pause"]
        samples = prosody.decode_audio(clip.read_bytes())
        frames = _frames(model, extractor, samples)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **_pool(frames, events))
        done += 1
        audio_sec += len(samples) / prosody.SAMPLE_RATE
        if done % 20 == 0 or name == "ami":
            rate = audio_sec / max(1e-6, time.perf_counter() - started)
            print(f"  {done}/{len(jobs)} clips, {audio_sec / 60:.1f} min of audio so far, "
                  f"{rate:.2f}x real time", flush=True)
    print(f"Done: {done}/{len(jobs)} clips in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
