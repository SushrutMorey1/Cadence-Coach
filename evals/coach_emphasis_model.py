"""
coach_emphasis_model.py — Learned emphasis detectors, graded on read AND conversational speech
=================================================================================================
Word-level emphasis matters (stress on a different word changes the meaning), so
this compares detectors that decide per word:

  • the hand rule (longer AND louder, chosen in coach_score.py), measured on Nyra's
    word timings rather than AMI's aligner (AMI's words run ~40% long);
  • logistic regression, gradient-boosted trees (the XGBoost family; scikit-learn's
    histogram implementation) and a small neural net (MLP), all on the same
    per-word ACOUSTIC features — never the word itself, so a model cannot learn
    where stress "should" go, only where it was heard.

Training: StressTest train half only (~720 words). Hyper-parameters and the decision
threshold come from 5-fold cross-validation inside the train half, grouped by
sentence. Grading, never used for any choice:
  1. StressTest test half (read speech);
  2. the 59 words from the two blind listening batches on AMI (conversation),
     answer s = stressed, h/n = not. These were sampled from earlier detectors'
     groups, so they compare methods; they are not a population estimate.

    python -m evals.coach_emphasis_model
"""

import csv
import difflib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services import speech_tokens  # noqa: E402
from evals import coach_score, coach_stt  # noqa: E402

DATA = ROOT / "evals" / "out" / "coach_data"
LISTEN = ROOT / "evals" / "out" / "coach_listen"
SOURCE = "nyra-live"
SPOKEN = ("word", "repetition", "cutoff", "disfluent", "correction")
SEED = 11

FEATURES = [
    "loud_db", "pitch_st", "log_stretch", "z_loud", "z_pitch", "z_long", "pitch_range_st", "pitch_rise_st",
    "pitch_missing", "loud_vs_nb", "long_vs_nb", "pitch_vs_nb", "loud_over_nb_max", "long_over_nb_max",
    "loud_vs_win2", "long_vs_win2", "pause_before", "pause_after",
]


# ── features ────────────────────────────────────────────────────────

def _v(x, default=0.0):
    return default if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def features_for(events: list) -> list:
    """Per spoken event (non-pause, spoken kind) a dict of acoustic features; None for other events."""
    seq = [i for i, e in enumerate(events) if e["type"] in SPOKEN and e.get("prosody")]
    pos = {i: k for k, i in enumerate(seq)}
    out = [None] * len(events)

    def val(i, key):
        p = events[i]["prosody"]
        if key == "log_stretch":
            return math.log(max(_v(p.get("stretch"), 1.0), 1e-3))
        return _v(p.get(key))

    for i in seq:
        p, k = events[i]["prosody"], pos[i]
        nb = [seq[j] for j in (k - 1, k + 1) if 0 <= j < len(seq)]
        win = [seq[j] for j in range(k - 2, k + 3) if 0 <= j < len(seq) and j != k]
        z = p.get("z") or {}

        def contrast(key, group, how="mean"):
            if not group:
                return 0.0
            vals = [val(j, key) for j in group]
            ref = max(vals) if how == "max" else sum(vals) / len(vals)
            return val(i, key) - ref

        prev_end = events[seq[k - 1]]["end"] if k > 0 else None
        next_start = events[seq[k + 1]]["start"] if k + 1 < len(seq) else None
        out[i] = {
            "loud_db": val(i, "loud_db"), "pitch_st": val(i, "pitch_st"), "log_stretch": val(i, "log_stretch"),
            "z_loud": _v(z.get("loud")), "z_pitch": _v(z.get("pitch")), "z_long": _v(z.get("long")),
            "pitch_range_st": val(i, "pitch_range_st"), "pitch_rise_st": val(i, "pitch_rise_st"),
            "pitch_missing": 1.0 if p.get("pitch_st") is None else 0.0,
            "loud_vs_nb": contrast("loud_db", nb), "long_vs_nb": contrast("log_stretch", nb),
            "pitch_vs_nb": contrast("pitch_st", nb),
            "loud_over_nb_max": contrast("loud_db", nb, "max"), "long_over_nb_max": contrast("log_stretch", nb, "max"),
            "loud_vs_win2": contrast("loud_db", win), "long_vs_win2": contrast("log_stretch", win),
            "pause_before": min(2.0, max(0.0, events[i]["start"] - prev_end)) if prev_end is not None else 1.0,
            "pause_after": min(2.0, max(0.0, next_start - events[i]["end"])) if next_start is not None else 1.0,
            # kept for the hand rule, not used as model inputs
            "_rule_row": {"z": z, "loud_db": p.get("loud_db")},
        }
    return out


# ── datasets ────────────────────────────────────────────────────────

def stresstest_rows() -> list:
    folder = DATA / "stresstest"
    rows = []
    for ref_path in sorted(folder.glob("*.ref.json")):
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        clip = next((p for p in folder.glob(ref_path.name[: -len(".ref.json")] + ".*")
                     if p.suffix.lower() in coach_stt.AUDIO), None)
        result = clip and coach_stt.analyse(SOURCE, clip)
        if not result:
            continue
        events = [e for e in result[1]["events"] if e["type"] != "pause"]
        feats = features_for(events)
        words = ref["text"].split()
        labels = ref["binary"] if len(ref["binary"]) == len(words) else \
            [1 if i in set(ref["stressed_indices"]) else 0 for i in range(len(words))]
        sm = difflib.SequenceMatcher(a=[speech_tokens.bare(w) for w in words],
                                     b=[speech_tokens.bare(e["text"]) for e in events], autojunk=False)
        for b in sm.get_matching_blocks():
            for k in range(b.size):
                f = feats[b.b + k]
                if f is not None:
                    rows.append({**f, "label": labels[b.a + k], "group": str(ref["transcription_id"]),
                                 "split": ref["split"], "ssl_key": ("stresstest", clip.stem, b.b + k)})
    return rows


def conversation_rows() -> list:
    """The listening-check words, measured on Nyra's timings for the whole AMI clip."""
    feats_by_clip = {}

    def nyra_features(clip):
        if clip not in feats_by_clip:
            result = coach_stt.analyse(SOURCE, DATA / "ami" / f"{clip}.wav")
            events = [e for e in result[1]["events"] if e["type"] != "pause"]
            feats = features_for(events)
            ref = json.loads((DATA / "ami" / f"{clip}.ref.json").read_text(encoding="utf-8"))
            rw = [t for t in ref["tokens"] if t["kind"] in ("word", "repetition", "cutoff", "filler", "backchannel")]
            sm = difflib.SequenceMatcher(a=[speech_tokens.bare(t["text"]) for t in rw],
                                         b=[speech_tokens.bare(e["text"]) for e in events], autojunk=False)
            by_start = {}
            for b in sm.get_matching_blocks():
                for k in range(b.size):
                    by_start[round(rw[b.a + k]["start"], 3)] = feats[b.b + k]
            feats_by_clip[clip] = by_start
        return feats_by_clip[clip]

    rows, skipped = [], 0
    for key_path, ans_path in ((LISTEN / "key.json", LISTEN / "answers.csv"),
                               (LISTEN / "batch2" / "key.json", LISTEN / "batch2" / "answers.csv")):
        if not key_path.exists() or not ans_path.exists():
            continue
        items = {it["item"]: it for it in json.loads(key_path.read_text(encoding="utf-8"))}
        with open(ans_path, newline="", encoding="utf-8") as f:
            answers = list(csv.DictReader(f))
        col = next(c for c in answers[0] if c.startswith("answer"))
        for r in answers:
            a = (r[col] or "").strip().lower()[:1]
            if a not in ("s", "h", "n"):
                continue
            it = items[int(r["item"])]
            f = nyra_features(it["clip"]).get(round(it["start"], 3))
            if f is None:
                skipped += 1
                continue
            rows.append({**f, "label": 1 if a == "s" else 0, "word": it["word"]})
    return rows, skipped


# ── models ──────────────────────────────────────────────────────────

def _matrix(rows):
    return np.array([[r[k] for k in FEATURES] for r in rows], dtype=float), np.array([r["label"] for r in rows])


def _prf(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return (*coach_score.prf(tp, fp, fn), (tp, fp, fn))


def _best_threshold(y, prob):
    best = (0.0, 0.5)
    for t in np.linspace(0.1, 0.9, 81):
        f = _prf(y, (prob >= t).astype(int))[2] or 0.0
        if f > best[0]:
            best = (f, float(t))
    return best


def candidates():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    yield "logistic regression", [
        (f"C={c}", lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000)))
        for c in (0.03, 0.1, 0.3, 1.0, 3.0)]
    yield "gradient-boosted trees", [
        (f"depth={d},lr={lr},l2={l2}", lambda d=d, lr=lr, l2=l2: HistGradientBoostingClassifier(
            max_depth=d, learning_rate=lr, l2_regularization=l2, max_iter=200, class_weight="balanced",
            random_state=SEED))
        for d in (2, 3) for lr in (0.03, 0.1) for l2 in (0.0, 1.0)]
    yield "neural net (MLP)", [
        (f"hidden={h},alpha={a}", lambda h=h, a=a: make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=h, alpha=a, max_iter=3000, random_state=SEED)))
        for h in ((8,), (16,), (16, 8)) for a in (0.01, 0.1, 1.0)]


LABEL_PASS = os.environ.get("COACH_LABELS", "first")   # first | second | agreed (both passes give the same answer)


def _answers_for_batch(b: int) -> dict:
    """{first-pass item: answer} using COACH_LABELS."""
    from evals import coach_listen

    first = coach_listen._pass_answers(b, False)
    if LABEL_PASS == "first":
        return first
    second = coach_listen._pass_answers(b, True)
    if LABEL_PASS == "second":
        return second
    return {k: a for k, a in first.items() if second.get(k) == a}


def random_conversation_rows() -> list:
    """Listening batches 3–6: words drawn at random (no detector), cut and measured on Nyra's timings."""
    rows = []
    events_by_clip = {}
    for b in range(3, 7):
        folder = LISTEN / f"batch{b}"
        if not (folder / "key.json").exists():
            continue
        items = {it["item"]: it for it in json.loads((folder / "key.json").read_text(encoding="utf-8"))}
        for item_no, a in sorted(_answers_for_batch(b).items()):
            it = items[item_no]
            if it["clip"] not in events_by_clip:
                result = coach_stt.analyse(SOURCE, DATA / "ami" / f"{it['clip']}.wav")
                events = [e for e in result[1]["events"] if e["type"] != "pause"]
                events_by_clip[it["clip"]] = features_for(events)
            feat = events_by_clip[it["clip"]][it["event_index"]]
            if feat is not None:
                rows.append({**feat, "label": 1 if a == "s" else 0, "answer": a, "clip": it["clip"],
                             "group": f"{it['clip']}", "batch": b,
                             "ssl_key": ("ami", it["clip"], it["event_index"])})
    return rows


def cmd_conversation() -> int:
    """
    Leave-one-speaker-out on the random conversational labels: train on StressTest (train half) plus the
    labels of three AMI speakers, test on the fourth. Settings and threshold are chosen by cross-validation
    inside the training speakers (the threshold on their conversational words). Every speaker is the test
    speaker once; the four sets of predictions are pooled for the headline number.
    """
    from sklearn.model_selection import GroupKFold

    st_train = [r for r in stresstest_rows() if r["split"] == "train"]
    conv = random_conversation_rows()
    if not conv:
        print("No answered random batches (3–6) found.")
        return 1
    clips = sorted({r["clip"] for r in conv})
    base = sum(r["label"] for r in conv) / len(conv)
    print(f"Random conversational words: {len(conv)} ({sum(r['label'] for r in conv)} stressed, base rate {base:.0%}); "
          f"StressTest train words: {len(st_train)}\n")

    saved = json.loads(coach_score.PARAMS_FILE.read_text(encoding="utf-8"))["params"]
    families = {name: configs for name, configs in candidates()}
    small = {"logistic regression": families["logistic regression"][1::2],          # C = 0.1, 1.0
             "gradient-boosted trees": families["gradient-boosted trees"][::2],
             "neural net (MLP)": [c for c in families["neural net (MLP)"] if "alpha=1.0" in c[0] or "alpha=0.1" in c[0]][:4]}
    pooled = {name: {"y": [], "p": []} for name in ["hand rule: longer AND louder", *[f"{n} (read only)" for n in small],
                                                     *[f"{n} (read + conversation)" for n in small]]}
    per_speaker = {name: {} for name in pooled}

    for held in clips:
        test = [r for r in conv if r["clip"] == held]
        conv_train = [r for r in conv if r["clip"] != held]
        Xte, yte = _matrix(test)
        rule_pred = np.array([1 if predict_rule(r, saved) else 0 for r in test])
        pooled["hand rule: longer AND louder"]["y"] += list(yte)
        pooled["hand rule: longer AND louder"]["p"] += list(rule_pred)
        per_speaker["hand rule: longer AND louder"][held] = _prf(yte, rule_pred)[2]
        for with_conv in (False, True):
            # conversational rows repeated so the three speakers weigh about as much as the read sentences
            reps = max(1, round(len(st_train) / max(1, len(conv_train)))) if with_conv else 0
            train = st_train + conv_train * reps
            X, y = _matrix(train)
            groups = np.array([r["group"] for r in train])
            is_conv = np.array([1 if "clip" in r else 0 for r in train])
            for family, configs in small.items():
                best = None
                for label, make in configs:
                    oof = np.zeros(len(y))
                    for tr, va in GroupKFold(n_splits=4).split(X, y, groups):
                        oof[va] = make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
                    pick = is_conv == 1 if with_conv else np.ones(len(y), bool)
                    f, thr = _best_threshold(y[pick], oof[pick])
                    if best is None or f > best[0]:
                        best = (f, thr, make)
                _, thr, make = best
                pred = (make().fit(X, y).predict_proba(Xte)[:, 1] >= thr).astype(int)
                name = f"{family} ({'read + conversation' if with_conv else 'read only'})"
                pooled[name]["y"] += list(yte)
                pooled[name]["p"] += list(pred)
                per_speaker[name][held] = _prf(yte, pred)[2]
        print(f"  tested on {held}: {len(test)} words, {int(yte.sum())} stressed")

    fmt = lambda v: "  - " if v is None else f"{v:.2f}"   # noqa: E731
    print(f"\n{'detector (tested on an unseen speaker)':44} {'P':>5} {'R':>5} {'F1':>5}   per-speaker F1 "
          + " ".join(c[4:] for c in clips))
    allpos_f1 = 2 * base / (1 + base)
    print(f"{'chance: flag words at random, 22% of them':44} {base:>5.2f} {base:>5.2f} {base:>5.2f}")
    print(f"{'flag every word':44} {base:>5.2f} {1:>5.2f} {allpos_f1:>5.2f}")
    for name, d in pooled.items():
        p, r, f, counts = _prf(np.array(d["y"]), np.array(d["p"]))
        sp = " ".join(f"{fmt(per_speaker[name].get(c)):>9}" for c in clips)
        print(f"{name:44} {fmt(p):>5} {fmt(r):>5} {fmt(f):>5}   {sp}   {counts}")
    print("\nCounts are (correct flags, false flags, missed) pooled over the four held-out speakers.")
    return 0


# ── pretrained speech features (WavLM Base+, evals/coach_ssl_features.py) ──

SSL_DIR = DATA / "ssl"
SSL_LAYERS = (3, 6, 9, 12)
SSL_PCA = 32
_ssl_cache = {}


def _ssl_vectors(kind: str, clip: str, layer: int):
    key = (kind, clip)
    if key not in _ssl_cache:
        path = SSL_DIR / kind / f"{clip}.npz"
        _ssl_cache[key] = dict(np.load(path)) if path.exists() else None
    data = _ssl_cache[key]
    return None if data is None else data[f"layer_{layer}"].astype(np.float32)


def ssl_matrix(rows: list, layer: int) -> np.ndarray:
    """Per row: the word's WavLM vector, its difference from the neighbouring words', then the acoustic features."""
    out = []
    for r in rows:
        kind, clip, i = r["ssl_key"]
        vec = _ssl_vectors(kind, clip, layer)
        if vec is None:
            raise FileNotFoundError(f"No WavLM features for {kind}/{clip}: run python -m evals.coach_ssl_features")
        nb = [vec[j] for j in (i - 1, i + 1) if 0 <= j < len(vec)]
        contrast = vec[i] - (np.mean(nb, axis=0) if nb else vec[i])
        out.append(np.concatenate([vec[i], contrast, [r[k] for k in FEATURES]]))
    return np.array(out, dtype=np.float64)


def ssl_candidates():
    """(name, layer, factory) — WavLM part reduced by PCA fitted on training data only, acoustic part scaled."""
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n_ssl = 2 * 768

    def prep():
        return ColumnTransformer([
            ("wavlm", make_pipeline(StandardScaler(), PCA(n_components=SSL_PCA, random_state=SEED)), list(range(n_ssl))),
            ("acoustic", StandardScaler(), list(range(n_ssl, n_ssl + len(FEATURES))))])

    for layer in SSL_LAYERS:
        for c in (0.1, 1.0):
            yield (f"WavLM L{layer} + logistic C={c}", layer,
                   lambda c=c: make_pipeline(prep(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000)))
        yield (f"WavLM L{layer} + MLP", layer,
               lambda: make_pipeline(prep(), MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=3000,
                                                           random_state=SEED)))


def _choose_ssl(train, is_conv_pick, groups, n_splits):
    """Best (layer, factory, threshold) by grouped cross-validation on the training rows."""
    from sklearn.model_selection import GroupKFold

    y = np.array([r["label"] for r in train])
    mats = {layer: ssl_matrix(train, layer) for layer in SSL_LAYERS}
    best = None
    for name, layer, make in ssl_candidates():
        X = mats[layer]
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
            oof[va] = make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        f, thr = _best_threshold(y[is_conv_pick], oof[is_conv_pick])
        if best is None or f > best[0]:
            best = (f, name, layer, make, thr)
    return best, mats, y


def cmd_ssl() -> int:
    """WavLM features + small classifiers, graded exactly like the acoustic-only models."""
    st = stresstest_rows()
    train = [r for r in st if r["split"] == "train"]
    test = [r for r in st if r["split"] == "test"]
    conv = random_conversation_rows()
    fmt = lambda v: "  - " if v is None else f"{v:.2f}"   # noqa: E731

    # 1. read speech: choose on the train half, grade on the test half
    groups = np.array([r["group"] for r in train])
    (f_cv, name, layer, make, thr), mats, y = _choose_ssl(train, np.ones(len(train), bool), groups, 5)
    model = make().fit(mats[layer], y)
    Xte, yte = ssl_matrix(test, layer), np.array([r["label"] for r in test])
    p, r, f, counts = _prf(yte, (model.predict_proba(Xte)[:, 1] >= thr).astype(int))
    print(f"Read speech (StressTest test half): chosen {name}, threshold {thr:.2f}, cv F1 {f_cv:.2f}")
    print(f"  precision {fmt(p)}  recall {fmt(r)}  F1 {fmt(f)}   {counts}   "
          "(acoustic-only best: MLP 0.82 / 0.73 / 0.77)\n", flush=True)

    # 2. conversation: leave one speaker out, read + three speakers' labels for training
    clips = sorted({r["clip"] for r in conv})
    all_y, all_p, per = [], [], {}
    for held in clips:
        conv_train = [r for r in conv if r["clip"] != held]
        reps = max(1, round(len(train) / max(1, len(conv_train))))
        tr_rows = train + conv_train * reps
        is_conv = np.array(["clip" in r for r in tr_rows])
        g = np.array([r["group"] for r in tr_rows])
        (f_cv, name, layer, make, thr), mats, y = _choose_ssl(tr_rows, is_conv, g, 4)
        held_rows = [r for r in conv if r["clip"] == held]
        pred = (make().fit(mats[layer], y).predict_proba(ssl_matrix(held_rows, layer))[:, 1] >= thr).astype(int)
        yh = np.array([r["label"] for r in held_rows])
        all_y += list(yh)
        all_p += list(pred)
        per[held] = (_prf(yh, pred)[2], name)
        print(f"  tested on {held}: chose {name}, threshold {thr:.2f}; F1 {fmt(per[held][0])}", flush=True)
    p, r, f, counts = _prf(np.array(all_y), np.array(all_p))
    base = sum(all_y) / len(all_y)
    print(f"\nConversation, unseen speaker, {len(all_y)} random words (base rate {base:.0%}):")
    print(f"  WavLM model:            precision {fmt(p)}  recall {fmt(r)}  F1 {fmt(f)}   {counts}")
    print("  best acoustic-only:     precision 0.34  recall 0.76  F1 0.47   (logistic, read + conversation)")
    print(f"  flag every word:        precision {base:.2f}  recall 1.00  F1 {2 * base / (1 + base):.2f}")
    return 0


def predict_rule(row, params):
    return coach_score.predict(row["_rule_row"], params)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "conversation":
        return cmd_conversation()
    if len(sys.argv) > 1 and sys.argv[1] == "ssl":
        return cmd_ssl()
    return cmd_read()


def cmd_read() -> int:
    from sklearn.model_selection import GroupKFold

    st_rows = stresstest_rows()
    train = [r for r in st_rows if r["split"] == "train"]
    test = [r for r in st_rows if r["split"] == "test"]
    conv, skipped = conversation_rows()
    if not train or not test:
        print("No StressTest transcripts for nyra-live: run coach_stt transcribe on the stresstest clips first.")
        return 1
    Xtr, ytr = _matrix(train)
    Xte, yte = _matrix(test)
    Xcv, ycv = _matrix(conv) if conv else (None, None)
    groups = np.array([r["group"] for r in train])
    print(f"StressTest (Nyra timings): train {len(train)} words ({ytr.sum()} stressed), test {len(test)} ({yte.sum()} stressed)")
    print(f"Conversation check: {len(conv)} listened words on Nyra timings ({ycv.sum() if conv else 0} heard as stressed;"
          f" {skipped} could not be matched to a Nyra word)\n")

    results = []
    saved = json.loads(coach_score.PARAMS_FILE.read_text(encoding="utf-8"))["params"]
    rule = lambda rows: np.array([1 if coach_score.predict(r["_rule_row"], saved) else 0 for r in rows])  # noqa: E731
    results.append(("hand rule: longer AND louder", "fixed", _prf(yte, rule(test)), _prf(ycv, rule(conv)) if conv else None))

    cv = GroupKFold(n_splits=5)
    importances = None
    for family, configs in candidates():
        best = None
        for label, make in configs:
            oof = np.zeros(len(ytr))
            for tr_idx, va_idx in cv.split(Xtr, ytr, groups):
                model = make().fit(Xtr[tr_idx], ytr[tr_idx])
                oof[va_idx] = model.predict_proba(Xtr[va_idx])[:, 1]
            f, thr = _best_threshold(ytr, oof)
            if best is None or f > best[0]:
                best = (f, thr, label, make)
        f_cv, thr, label, make = best
        model = make().fit(Xtr, ytr)
        test_pred = (model.predict_proba(Xte)[:, 1] >= thr).astype(int)
        conv_pred = (model.predict_proba(Xcv)[:, 1] >= thr).astype(int) if conv else None
        results.append((family, f"{label}, threshold {thr:.2f}, cv F1 {f_cv:.2f}", _prf(yte, test_pred),
                        _prf(ycv, conv_pred) if conv else None))
        if family == "logistic regression":
            coefs = model[-1].coef_[0]
            importances = sorted(zip(FEATURES, coefs), key=lambda kv: -abs(kv[1]))

    fmt = lambda v: "  - " if v is None else f"{v:.2f}"   # noqa: E731
    print(f"{'detector':30} {'StressTest test':>22} {'conversation (59 words)':>26}")
    print(f"{'':30} {'P     R     F1':>22} {'P     R     F1':>26}")
    for name, how, (p, r, f, _), conv_m in results:
        cp = "" if conv_m is None else f"{fmt(conv_m[0])}  {fmt(conv_m[1])}  {fmt(conv_m[2])}  {conv_m[3]}"
        print(f"{name:30} {fmt(p):>8}  {fmt(r)}  {fmt(f)}     {cp:>30}")
        print(f"{'':30}   ({how})")
    if importances:
        print("\nLogistic regression, strongest inputs (standardised coefficients; + means 'more likely stressed'):")
        for name, c in importances[:8]:
            print(f"  {name:18} {c:+.2f}")
    print("\nConversation counts are (correct flags, false flags, missed). Nothing on either test set was used to\n"
          "choose a model, its settings or its threshold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
