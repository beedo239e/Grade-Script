"""Handwriting OCR for Arabic + English answer sheets.

Pipeline for every answer region:
  1. split the region into text lines (horizontal ink projection) - TrOCR/CRNN read one line at a time
  2. read each line with the Arabic model and/or the English model
  3. in "auto" mode keep whichever reading the models are more confident about
  4. return the text, per-line details and an overall confidence (mean token probability)

Configuration (environment variables):
  GRADESCRIPT_OCR_LANG   auto | ar | en               (default auto)
  GRADESCRIPT_AR_ENGINE  trocr | crnn                 (default trocr)
  GRADESCRIPT_AR_OCR     path or hub id of the Arabic TrOCR  (default: models/trocr-khatt if present)
  GRADESCRIPT_AR_CRNN    path of the CRNN checkpoint        (default: models/crnn/best.pt)
  GRADESCRIPT_EN_OCR     hub id of the English TrOCR      (default microsoft/trocr-base-handwritten)
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_LOCAL_AR = os.path.join(REPO_ROOT, "models", "trocr-khatt")
_LOCAL_CRNN = os.path.join(REPO_ROOT, "models", "crnn", "best.pt")

LOW_CONFIDENCE = 0.55


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default) or default


def segment_lines(gray: np.ndarray, min_height: int = 12) -> List[np.ndarray]:
    """Split a grayscale answer region into text-line images using a horizontal ink profile."""
    try:
        import cv2
    except ImportError:
        return [gray]
    if gray.size == 0:
        return []
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop speckles
    profile = ink.sum(axis=1).astype(np.float32) / 255.0
    k = max(3, gray.shape[0] // 150)
    profile = np.convolve(profile, np.ones(k) / k, mode="same")
    thresh = max(2.0, 0.08 * float(profile.max() or 0))
    rows = profile > thresh

    bands, start = [], None
    for y, on in enumerate(rows):
        if on and start is None:
            start = y
        elif not on and start is not None:
            bands.append([start, y])
            start = None
    if start is not None:
        bands.append([start, len(rows)])

    # merge bands split by Arabic dots / descenders, drop tiny noise bands
    merged: List[List[int]] = []
    for b in bands:
        if merged and b[0] - merged[-1][1] < max(6, min_height // 2):
            merged[-1][1] = b[1]
        else:
            merged.append(b)
    merged = [b for b in merged if b[1] - b[0] >= min_height]
    if len(merged) <= 1:
        return [gray]

    lines = []
    for y0, y1 in merged:
        pad = max(4, (y1 - y0) // 5)
        crop = gray[max(0, y0 - pad): min(gray.shape[0], y1 + pad)]
        cols = np.where(ink[max(0, y0 - pad): y1 + pad].sum(axis=0) > 0)[0]
        if len(cols):
            crop = crop[:, max(0, cols.min() - 8): cols.max() + 8]
        lines.append(crop)
    return lines


class _TrOCR:
    def __init__(self, model_id: str, device: str):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.processor = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.model_id = model_id
        # Models fine-tuned on the KHATT HF mirror learn its reversed (visual-order) labels;
        # such a model ships gradescript.json {"reverse_output": true} and we restore logical order.
        self.reverse_output = False
        meta = os.path.join(model_id, "gradescript.json")
        if os.path.isfile(meta):
            import json
            with open(meta, encoding="utf-8") as f:
                self.reverse_output = bool(json.load(f).get("reverse_output"))

    @torch.no_grad()
    def recognize(self, gray: np.ndarray) -> tuple[str, float]:
        rgb = Image.fromarray(gray).convert("RGB")
        pix = self.processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)
        out = self.model.generate(pix, max_new_tokens=128, num_beams=4, early_stopping=True,
                                  output_scores=True, return_dict_in_generate=True)
        text = self.processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
        if self.reverse_output:
            text = text[::-1].strip()
        try:
            scores = self.model.compute_transition_scores(out.sequences, out.scores, out.beam_indices,
                                                          normalize_logits=False)
            conf = float(torch.exp(scores[0][scores[0] > -1e9]).mean())
        except Exception:
            conf = 0.5
        return text, conf


class HandwritingRecognizer:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            inst = super().__new__(cls)
            inst.device = "cuda" if torch.cuda.is_available() else "cpu"
            inst.engines: Dict[str, object] = {}
            inst.errors: Dict[str, str] = {}
            inst._attempted = set()
            cls._instance = inst
        return cls._instance

    # ---------------------------------------------------------------- loading
    @property
    def mode(self) -> str:
        return _env("GRADESCRIPT_OCR_LANG", "auto").lower()

    @property
    def _loaded(self) -> bool:  # kept for /api/health compatibility
        if _env("GRADESCRIPT_OCR_ENGINE", "local").lower() == "gemini" and os.environ.get("GEMINI_API_KEY"):
            return True
        return bool(self.engines)

    def _get(self, lang: str):
        if lang in self.engines:
            return self.engines[lang]
        if lang in self._attempted:
            return None
        self._attempted.add(lang)
        try:
            if lang == "ar" and _env("GRADESCRIPT_AR_ENGINE", "trocr") == "crnn":
                from app.services.handwriting.crnn import CRNNRecognizer
                path = _env("GRADESCRIPT_AR_CRNN", _LOCAL_CRNN)
                self.engines[lang] = CRNNRecognizer(path, self.device)
            elif lang == "ar":
                default = _LOCAL_AR if os.path.isdir(_LOCAL_AR) else "RayR1/trocr-base-arabic-handwritten"
                self.engines[lang] = _TrOCR(_env("GRADESCRIPT_AR_OCR", default), self.device)
            else:
                self.engines[lang] = _TrOCR(_env("GRADESCRIPT_EN_OCR", "microsoft/trocr-base-handwritten"), self.device)
            logger.info(f"Loaded {lang} OCR engine on {self.device}")
        except Exception as e:
            logger.warning(f"Could not load {lang} OCR engine: {e}")
            self.errors[lang] = str(e)[:300]
            return None
        return self.engines[lang]

    def load_model(self, *_args, **_kwargs):
        for lang in self._langs():
            self._get(lang)

    def _langs(self) -> List[str]:
        return {"ar": ["ar"], "en": ["en"]}.get(self.mode, ["ar", "en"])

    # ------------------------------------------------------------- inference
    def recognize_line(self, gray: np.ndarray) -> Dict:
        best = {"text": "", "confidence": 0.0, "language": None}
        for lang in self._langs():
            eng = self._get(lang)
            if eng is None:
                continue
            text, conf = eng.recognize(gray)
            if text and conf > best["confidence"]:
                best = {"text": text, "confidence": round(conf, 3), "language": lang}
        return best

    def recognize_crop_detailed(self, image_path: str) -> Dict:
        """Returns {text, confidence, lines:[{text, confidence, language}], status}."""
        if not os.path.exists(image_path):
            return {"text": "", "confidence": 0.0, "lines": [], "status": "missing"}
        try:
            gray = np.array(Image.open(image_path).convert("L"))
            if gray.std() < 5.0:
                return {"text": "[Blank or empty answer region]", "confidence": 1.0, "lines": [], "status": "blank"}

            if _env("GRADESCRIPT_OCR_ENGINE", "local").lower() == "gemini":
                from app.services.llm import gemini
                if gemini.enabled():
                    hint = {"ar": "Arabic", "en": "English"}.get(self.mode, "Arabic and/or English")
                    text = gemini.read_handwriting(image_path, hint)
                    if text is not None:
                        blank = text.startswith("[Blank")
                        return {"text": text, "confidence": 1.0 if blank else 0.9, "status": "blank" if blank else "ok",
                                "lines": [{"text": text, "confidence": 0.9, "language": self.mode, "engine": "gemini"}],
                                "engine": f"gemini:{gemini.model_name()}"}

            line_imgs = segment_lines(gray)
            if not any(self._get(lang) for lang in self._langs()):
                return {"text": "[Handwriting recognition unavailable: OCR model not loaded]",
                        "confidence": 0.0, "lines": [], "status": "unavailable"}

            lines = [self.recognize_line(li) for li in line_imgs]
            lines = [ln for ln in lines if ln["text"]]
            if not lines:
                return {"text": "[Unreadable handwriting]", "confidence": 0.0, "lines": [], "status": "unreadable"}
            total = sum(len(ln["text"]) for ln in lines)
            conf = sum(ln["confidence"] * len(ln["text"]) for ln in lines) / max(1, total)
            return {
                "text": "\n".join(ln["text"] for ln in lines),
                "confidence": round(conf, 3),
                "lines": lines,
                "status": "low_confidence" if conf < LOW_CONFIDENCE else "ok",
            }
        except Exception as e:
            logger.error(f"Inference error recognizing {image_path}: {e}")
            return {"text": f"[Error processing handwriting: {e}]", "confidence": 0.0, "lines": [], "status": "error"}

    def recognize_crop(self, image_path: str) -> str:
        return self.recognize_crop_detailed(image_path)["text"]


handwriting_service = HandwritingRecognizer()
