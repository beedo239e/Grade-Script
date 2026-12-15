"""Shared helpers for the Arabic handwriting (KHATT) training scripts.

- load_khatt(): loads KHATT line images + transcriptions from the Hugging Face Hub
- normalize_arabic(): the same normalization the grading engine uses
- preprocess_line() / augment_line(): OpenCV image pipeline
- cer() / wer(): error metrics
"""
from __future__ import annotations

import random
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image

KHATT_SOURCES = ["johnlockejrr/KHATT_v1.0_dataset", "benhachem/KHATT"]

# ---------------------------------------------------------------- text ----
_TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF = re.compile(r"[آأإٱ]")  # آ أ إ ٱ -> ا


def clean_label(text: str) -> str:
    """Light cleanup for training labels: keep letters/dots, drop tashkeel and tatweel."""
    text = unicodedata.normalize("NFKC", str(text))
    text = _TASHKEEL.sub("", text).replace(_TATWEEL, "")
    return re.sub(r"\s+", " ", text).strip()


def normalize_arabic(text: str) -> str:
    """Aggressive normalization used when comparing answers (not for training labels)."""
    text = clean_label(text)
    text = _ALEF.sub("ا", text)
    text = text.replace("ى", "ي")  # ى -> ي
    text = text.replace("ة", "ه")  # ة -> ه
    text = text.replace("ؤ", "و").replace("ئ", "ي")  # ؤ ئ
    return text


# ---------------------------------------------------------------- data ----
def _pick_columns(ds):
    feats = ds.features
    img_col = next(k for k, v in feats.items() if type(v).__name__ == "Image")
    names = [k for k in feats if k != img_col]
    preferred = [k for k in ("text", "transcription", "label", "ground_truth") if k in names]
    stringy = [k for k in names if "string" in str(getattr(feats[k], "dtype", ""))]
    txt_col = (preferred or stringy or names)[0]
    return img_col, txt_col


def load_khatt(source: str | None = None, seed: int = 42):
    """Return dict(train=[(PIL, text)], validation=[...], test=[...])."""
    from datasets import load_dataset

    last_err = None
    for name in ([source] if source else KHATT_SOURCES):
        try:
            dd = load_dataset(name)
            break
        except Exception as e:  # try the next mirror
            last_err = e
    else:
        raise RuntimeError(f"Could not load KHATT: {last_err}")

    splits = {}
    for split_name, ds in dd.items():
        img_col, txt_col = _pick_columns(ds)
        items = []
        for ex in ds:
            text = clean_label(ex[txt_col])
            if text:
                items.append((ex[img_col], text))
        splits[split_name] = items

    # Make sure we always have train / validation / test (70/15/15 like the paper)
    if "validation" not in splits or "test" not in splits:
        pool = [x for v in splits.values() for x in v]
        random.Random(seed).shuffle(pool)
        n = len(pool)
        a, b = int(n * 0.70), int(n * 0.85)
        splits = {"train": pool[:a], "validation": pool[a:b], "test": pool[b:]}
    return splits


# --------------------------------------------------------------- image ----
def to_gray(img) -> np.ndarray:
    if isinstance(img, Image.Image):
        img = np.array(img.convert("L"))
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def preprocess_line(img, height: int = 64, max_width: int = 1600) -> np.ndarray:
    """Grayscale -> crop to ink -> CLAHE -> resize to fixed height (keeps aspect). uint8, ink=dark."""
    g = to_gray(img)
    # crop surrounding white margins
    inv = 255 - g
    ys, xs = np.where(inv > 40)
    if len(xs) > 10:
        pad = 4
        g = g[max(0, ys.min() - pad): ys.max() + pad, max(0, xs.min() - pad): xs.max() + pad]
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    h, w = g.shape
    new_w = int(min(max_width, max(16, round(w * height / max(h, 1)))))
    return cv2.resize(g, (new_w, height), interpolation=cv2.INTER_AREA)


def augment_line(g: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mild, dot-safe augmentation for Arabic handwriting (uint8 grayscale)."""
    h, w = g.shape
    # small rotation + shear
    if rng.random() < 0.6:
        angle = rng.uniform(-2.0, 2.0)
        shear = rng.uniform(-0.25, 0.25)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        M[0, 1] += shear
        M[0, 2] -= shear * h / 2
        g = cv2.warpAffine(g, M, (w, h), borderValue=255, flags=cv2.INTER_LINEAR)
    # stroke thickness (tiny kernel so dots survive)
    r = rng.random()
    if r < 0.2:
        g = cv2.erode(g, np.ones((2, 2), np.uint8))   # thicker ink
    elif r < 0.35:
        g = cv2.dilate(g, np.ones((2, 1), np.uint8))  # thinner ink
    # blur / noise / contrast
    if rng.random() < 0.25:
        g = cv2.GaussianBlur(g, (3, 3), 0)
    if rng.random() < 0.3:
        alpha, beta = rng.uniform(0.75, 1.2), rng.uniform(-25, 25)
        g = cv2.convertScaleAbs(g, alpha=alpha, beta=beta)
    if rng.random() < 0.2:
        noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 8, g.shape)
        g = np.clip(g.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)
    # horizontal stretch
    if rng.random() < 0.3:
        f = rng.uniform(0.85, 1.15)
        g = cv2.resize(g, (max(16, int(w * f)), h), interpolation=cv2.INTER_LINEAR)
    return g


# ------------------------------------------------------------- metrics ----
def _lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(refs, hyps) -> float:
    errs = sum(_lev(r, h) for r, h in zip(refs, hyps))
    return errs / max(1, sum(len(r) for r in refs))


def wer(refs, hyps) -> float:
    errs = sum(_lev(r.split(), h.split()) for r, h in zip(refs, hyps))
    return errs / max(1, sum(len(r.split()) for r in refs))
