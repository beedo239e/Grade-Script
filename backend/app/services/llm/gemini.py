"""Optional Gemini backend: reads handwriting from an answer-region image and grades answers.

Turned on only when GEMINI_API_KEY is set and GRADESCRIPT_OCR_ENGINE / GRADESCRIPT_GRADER is "gemini".
Every result it produces is labelled with engine "gemini" so the teacher can see what produced it.

  GEMINI_KEY_FILE  text file with up to N keys, one per line (blank lines and # comments ignored)
  GEMINI_API_KEY   a single key (or several separated by commas)
  GEMINI_MODEL     default gemini-3.8-flash

When a key hits its quota / rate limit (429), is rejected (400/401/403) or the call fails,
the next key is used immediately; a failed key is rested for GEMINI_KEY_COOLDOWN seconds (default 600).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any, Dict, Optional

import threading
import time

import httpx

logger = logging.getLogger(__name__)
_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


_lock = threading.Lock()
_state = {"i": 0, "resting": {}}  # key index -> time it may be used again


def _keys() -> list:
    keys = []
    path = os.environ.get("GEMINI_KEY_FILE")
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as f:
            keys += [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    keys += [k.strip() for k in os.environ.get("GEMINI_API_KEY", "").split(",") if k.strip()]
    return list(dict.fromkeys(keys))


def enabled() -> bool:
    return bool(_keys())


def key_status() -> dict:
    keys, now = _keys(), time.time()
    return {"keys": len(keys), "active_key": _state["i"] % len(keys) + 1 if keys else None,
            "resting": sorted(i + 1 for i, t in _state["resting"].items() if t > now)}


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def _call(parts, json_mode: bool = False, timeout: float = 90.0) -> str:
    body: Dict[str, Any] = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    keys = _keys()
    if not keys:
        raise RuntimeError("no Gemini API key configured")
    cooldown = float(os.environ.get("GEMINI_KEY_COOLDOWN", "600"))
    last_err = None
    for _ in range(len(keys)):
        with _lock:
            now = time.time()
            # first key that is not resting, starting from the current one
            order = [(_state["i"] + k) % len(keys) for k in range(len(keys))]
            idx = next((j for j in order if _state["resting"].get(j, 0) <= now), order[0])
            _state["i"] = idx
        try:
            r = httpx.post(_URL.format(model=model_name()), json=body, timeout=timeout,
                           headers={"x-goog-api-key": keys[idx]})
            if r.status_code in (400, 401, 403, 429) or r.status_code >= 500:
                raise httpx.HTTPStatusError(f"key #{idx + 1}: HTTP {r.status_code}", request=r.request, response=r)
            r.raise_for_status()
            break
        except Exception as e:  # quota, bad key, network: rest this key and move to the next one
            last_err = e
            logger.warning(f"Gemini key #{idx + 1} failed ({str(e)[:120]}); switching to the next key")
            with _lock:
                _state["resting"][idx] = time.time() + cooldown
                _state["i"] = (idx + 1) % len(keys)
    else:
        raise RuntimeError(f"all {len(keys)} Gemini keys failed: {last_err}")
    cand = (r.json().get("candidates") or [{}])[0]
    return "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])).strip()


def read_handwriting(image_path: str, language_hint: str = "English") -> Optional[str]:
    """Transcribe the handwriting in one answer-region image. None on failure."""
    try:
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"
        prompt = (f"This is a cropped region of a student's handwritten exam answer sheet ({language_hint}). "
                  "Transcribe exactly what the student wrote, line by line, keeping question labels like "
                  "'Q3' or '5.' if present. Do not correct spelling or add anything. If the region is blank, "
                  "reply with exactly: [Blank or empty answer region]")
        return _call([{"inline_data": {"mime_type": mime, "data": data}}, {"text": prompt}])
    except Exception as e:  # network / quota / key problems -> caller falls back to the local model
        logger.warning(f"Gemini OCR failed: {e}")
        return None


def grade(question: str, reference: str, student: str, max_marks: float,
          rubric: str = "", keywords: str = "", alternatives: str = "") -> Optional[Dict[str, Any]]:
    """Grade one answer against the reference/rubric. Returns the grading-engine dict shape, or None."""
    prompt = f"""You are a fair university exam grader. Grade the student's answer.
Question: {question}
Reference answer: {reference}
Alternative acceptable answers: {alternatives or "none"}
Essential keywords: {keywords or "none"}
Rubric (JSON list of criterion/marks, may be empty): {rubric or "[]"}
Maximum marks: {max_marks}
Student answer (from handwriting recognition, may contain small OCR errors - judge meaning, not spelling):
{student}

Return JSON only:
{{"marks": number between 0 and {max_marks},
  "rationale": "one or two sentences",
  "concepts_identified": [strings], "missing_concepts": [strings],
  "rubric_scores": [{{"criterion": str, "max_marks": number, "awarded_marks": number, "satisfied": bool}}],
  "review_needed": bool}}"""
    try:
        raw = _call([{"text": prompt}], json_mode=True)
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip()
        d = json.loads(raw)
        marks = max(0.0, min(float(max_marks), float(d.get("marks", 0))))
        return {
            "suggested_marks": round(marks, 1),
            "concepts_identified": d.get("concepts_identified", []),
            "missing_concepts": d.get("missing_concepts", []),
            "semantic_similarity": round(marks / max_marks, 3) if max_marks else 0.0,
            "rationale": f"[Gemini] {d.get('rationale', '')}".strip(),
            "feedback": d.get("rationale", ""),
            "review_needed": bool(d.get("review_needed", False)),
            "rubric_scores": d.get("rubric_scores", []),
            "semantic_model": f"gemini:{model_name()}",
        }
    except Exception as e:
        logger.warning(f"Gemini grading failed: {e}")
        return None
