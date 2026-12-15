"""Optional Gemini backend: reads handwriting from an answer-region image and grades answers.

Turned on only when GEMINI_API_KEY is set and GRADESCRIPT_OCR_ENGINE / GRADESCRIPT_GRADER is "gemini".
Every result it produces is labelled with engine "gemini" so the teacher can see what produced it.

  GEMINI_API_KEY   your Google AI Studio key
  GEMINI_MODEL     default gemini-3.8-flash
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)
_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def enabled() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def _call(parts, json_mode: bool = False, timeout: float = 90.0) -> str:
    body: Dict[str, Any] = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    r = httpx.post(_URL.format(model=model_name()), json=body, timeout=timeout,
                   headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    r.raise_for_status()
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
