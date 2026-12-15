import os
import re
import json
from typing import List, Dict, Any, Tuple
import logging

from app.services.text.arabic import (
    ARABIC_MCQ_LETTERS,
    contains_concept,
    content_words,
    normalize_mixed,
)

# Multilingual model: understands Arabic and English (and mixed answers).
DEFAULT_EMBEDDER = os.environ.get(
    "GRADESCRIPT_EMBEDDER", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

logger = logging.getLogger(__name__)

class GradingEngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GradingEngine, cls).__new__(cls)
            cls._instance.embedder = None
            cls._instance._embedder_loaded = False
            cls._instance._embedder_attempted = False
            cls._instance.embedder_error = ""
        return cls._instance

    def load_embedder(self, model_name: str = DEFAULT_EMBEDDER):
        if self._embedder_loaded:
            return
        self._embedder_attempted = True
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer '{model_name}'...")
            self.embedder = SentenceTransformer(model_name)
            self._embedder_loaded = True
            logger.info("SentenceTransformer loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load SentenceTransformer: {e}. Fallback grading active.")
            self.embedder_error = str(e)[:300]
            self._embedder_loaded = False

    def ensure_embedder(self):
        """Lazy-load the semantic model once (the original app never loaded it outside tests)."""
        if not self._embedder_loaded and not self._embedder_attempted:
            self.load_embedder()

    def normalize_text(self, text: str) -> str:
        """Arabic + English normalization (tashkeel, alef/ta-marbuta/ya forms, punctuation)."""
        return normalize_mixed(text or "")

    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Calculates cosine similarity between student answer and reference answer.
        """
        norm1 = self.normalize_text(text1)
        norm2 = self.normalize_text(text2)
        if not norm1 or not norm2:
            return 0.0

        self.ensure_embedder()
        if self._embedder_loaded and self.embedder is not None:
            try:
                from sentence_transformers import util
                emb1 = self.embedder.encode(norm1, convert_to_tensor=True)
                emb2 = self.embedder.encode(norm2, convert_to_tensor=True)
                cos_sim = util.cos_sim(emb1, emb2).item()
                return max(0.0, min(1.0, float(cos_sim)))
            except Exception as e:
                logger.error(f"Semantic similarity calculation error: {e}")

        # Fallback: Jaccard similarity between word sets
        words1 = set(norm1.split())
        words2 = set(norm2.split())
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        return float(len(intersection) / len(union)) if union else 0.0

    def extract_and_match_concepts(
        self, student_text: str, essential_keywords_str: str, reference_text: str
    ) -> Tuple[List[str], List[str]]:
        """
        Identifies presence and absence of essential concepts/keywords.
        """
        normalized_student = self.normalize_text(student_text)
        
        # Parse essential keywords (comma, semicolon or Arabic comma separated)
        keywords: List[str] = []
        if essential_keywords_str:
            for kw in re.split(r"[,;،؛]", essential_keywords_str):
                clean = normalize_mixed(kw)
                if clean:
                    keywords.append(clean)

        # If no explicit keywords given, extract key content words from reference answer
        if not keywords and reference_text:
            keywords = content_words(reference_text, limit=6)

        matched = []
        missing = []
        for kw in keywords:
            if contains_concept(normalized_student, kw):
                matched.append(kw)
            else:
                missing.append(kw)

        return matched, missing

    def evaluate_answer(
        self,
        student_text: str,
        reference_text: str,
        max_marks: float,
        essential_keywords_str: str = "",
        rubric_criteria: str = "",
        alternative_answers_str: str = "",
        negative_marking: float = 0.0,
        question_type: str = "subjective",
        question_text: str = ""
    ) -> Dict[str, Any]:
        """
        Evaluates answer using multi-factor transparent criteria:
        1. Blank or unreadable checks
        2. MCQ option matching for multiple-choice questions
        3. Essential concept coverage ratio (40% weight)
        4. Semantic similarity score (50% weight) - checks primary reference answer and acceptable alternatives
        5. Length/completeness heuristic (10% weight)
        6. Rubric-based partial-credit allocation if structured criteria configured
        7. Optional negative marking penalty for incorrect/unanswered questions
        """
        # Optional LLM grader (GRADESCRIPT_GRADER=gemini + GEMINI_API_KEY); local engine is the fallback.
        if os.environ.get("GRADESCRIPT_GRADER", "local").lower() == "gemini" and question_type.lower() != "mcq":
            from app.services.llm import gemini
            if gemini.enabled() and (student_text or "").strip() and "[blank" not in (student_text or "").lower():
                res = gemini.grade(question_text, reference_text, student_text, max_marks, rubric_criteria,
                                   essential_keywords_str, alternative_answers_str)
                if res is not None:
                    return res

        student_text = self._latinize_mcq(student_text or "", question_type)
        reference_text = self._latinize_mcq(reference_text or "", question_type)
        raw_lower = (student_text or "").lower()
        norm_student = self.normalize_text(student_text)
        self.ensure_embedder()
        semantic_ok = self._embedder_loaded

        # Check if question is an MCQ
        is_mcq = (question_type.lower() == "mcq") or bool(
            re.match(r"^[A-Fa-f]$", reference_text.strip())
            or re.match(r"^\([A-Fa-f]\)$", reference_text.strip())
        )

        if is_mcq:
            # Case MCQ Blank / Empty
            if (
                not norm_student
                or "[blank" in raw_lower
                or "[unreadable" in raw_lower
                or norm_student.startswith("blank")
                or norm_student.startswith("unreadable")
            ):
                ref_clean = reference_text.strip().upper()
                msg = f"Unanswered: No student answer detected for this MCQ (expected '{ref_clean}')."
                return {
                    "suggested_marks": 0.0,
                    "concepts_identified": [],
                    "missing_concepts": [f"Option {ref_clean}"],
                    "semantic_similarity": 0.0,
                    "rationale": msg,
                    "feedback": msg,
                    "review_needed": True,
                    "rubric_scores": []
                }

            # Extract student option letter
            opt_match = re.search(r"(?:^|[\s\(\[\:\.\-])([A-Fa-f])(?:[\)\]\.\s\:\-]|$)", student_text.strip())
            if not opt_match:
                words = re.findall(r"\b[A-Fa-f]\b", student_text.strip())
                student_opt = words[0].upper() if words else student_text.strip().upper()
            else:
                student_opt = opt_match.group(1).upper()

            ref_match = re.search(r"\b([A-Fa-f])\b", reference_text.strip())
            ref_opt = ref_match.group(1).upper() if ref_match else reference_text.strip().upper()

            if student_opt == ref_opt:
                msg = f"Correct MCQ option selected: {ref_opt} (matches reference '{ref_opt}')."
                return {
                    "suggested_marks": max_marks,
                    "concepts_identified": [f"Option {ref_opt}"],
                    "missing_concepts": [],
                    "semantic_similarity": 1.0,
                    "rationale": msg,
                    "feedback": msg,
                    "review_needed": False,
                    "rubric_scores": [
                        {
                            "criterion": f"Correct MCQ option ({ref_opt})",
                            "max_marks": max_marks,
                            "awarded_marks": max_marks,
                            "satisfied": True
                        }
                    ]
                }
            else:
                penalized = -abs(negative_marking) if negative_marking > 0 else 0.0
                msg = f"Incorrect MCQ option: selected '{student_opt}', does not match reference '{ref_opt}'."
                return {
                    "suggested_marks": penalized,
                    "concepts_identified": [],
                    "missing_concepts": [f"Option {ref_opt}"],
                    "semantic_similarity": 0.0,
                    "rationale": msg,
                    "feedback": msg,
                    "review_needed": False,
                    "rubric_scores": [
                        {
                            "criterion": f"Correct MCQ option ({ref_opt})",
                            "max_marks": max_marks,
                            "awarded_marks": 0.0,
                            "satisfied": False
                        }
                    ]
                }
        
        # Case 1: Empty or blank answer (Subjective)
        if (
            not norm_student
            or "[blank" in raw_lower
            or "[unreadable" in raw_lower
            or norm_student.startswith("blank")
            or norm_student.startswith("unreadable")
        ):
            kws = [kw.strip() for kw in essential_keywords_str.split(",") if kw.strip()]
            blank_msg = "No readable answer provided or answer space was left blank."
            return {
                "suggested_marks": 0.0,
                "concepts_identified": [],
                "missing_concepts": kws,
                "semantic_similarity": 0.0,
                "rationale": blank_msg,
                "feedback": blank_msg,
                "review_needed": True,
                "rubric_scores": []
            }

        # Case 2: Check similarity with reference answer AND any acceptable alternative answers
        primary_sim = self.compute_semantic_similarity(student_text, reference_text)
        best_sim = primary_sim
        matched_alt = None

        if alternative_answers_str:
            alt_list = []
            if alternative_answers_str.startswith("["):
                try:
                    alt_list = json.loads(alternative_answers_str)
                except Exception:
                    alt_list = [a.strip() for a in alternative_answers_str.split(";") if a.strip()]
            else:
                alt_list = [a.strip() for a in alternative_answers_str.split(";") if a.strip()]

            for alt in alt_list:
                if alt:
                    alt_sim = self.compute_semantic_similarity(student_text, alt)
                    if alt_sim > best_sim:
                        best_sim = alt_sim
                        matched_alt = alt

        # Case 3: Matching concepts
        matched_concepts, missing_concepts = self.extract_and_match_concepts(
            student_text, essential_keywords_str, reference_text
        )

        total_concepts = len(matched_concepts) + len(missing_concepts)
        concept_ratio = len(matched_concepts) / total_concepts if total_concepts > 0 else 0.8

        # Case 4: Length completeness check
        ref_len = len(self.normalize_text(reference_text).split())
        student_len = len(norm_student.split())
        length_ratio = min(1.0, student_len / max(1, ref_len * 0.5))

        # Case 5: Evaluate Structured Rubric Criteria
        structured_rubric = []
        if rubric_criteria:
            try:
                if rubric_criteria.strip().startswith("["):
                    structured_rubric = json.loads(rubric_criteria)
            except Exception:
                structured_rubric = []

        rubric_scores = []
        rubric_awarded_total = 0.0
        used_rubric_scoring = False

        if structured_rubric and isinstance(structured_rubric, list):
            used_rubric_scoring = True
            for r_item in structured_rubric:
                c_text = r_item.get("criterion", "")
                c_max = float(r_item.get("marks", 1.0))
                
                # Check semantic alignment of student text with this specific criterion
                c_sim = self.compute_semantic_similarity(student_text, c_text)
                
                # Also check keyword presence in student text (Arabic prefix-tolerant)
                c_words = content_words(c_text)
                c_word_hits = sum(1 for w in c_words if contains_concept(norm_student, w))
                c_word_ratio = (c_word_hits / len(c_words)) if c_words else 0.5

                c_score_ratio = (0.6 * c_sim) + (0.4 * c_word_ratio)
                satisfied = c_score_ratio >= 0.38 or best_sim >= 0.70

                if best_sim >= 0.80:
                    awarded = c_max
                elif satisfied:
                    fraction = min(1.0, c_score_ratio * 1.3)
                    awarded = round(fraction * c_max, 1)
                else:
                    awarded = 0.0

                rubric_scores.append({
                    "criterion": c_text,
                    "max_marks": c_max,
                    "awarded_marks": min(c_max, awarded),
                    "satisfied": satisfied
                })
                rubric_awarded_total += awarded

        # Determine suggested score
        if used_rubric_scoring and rubric_scores:
            raw_marks = min(max_marks, rubric_awarded_total)
        else:
            # Combined holistic score
            combined_score = (0.45 * concept_ratio) + (0.45 * best_sim) + (0.10 * length_ratio)
            combined_score = max(0.0, min(1.0, combined_score))
            raw_marks = round(combined_score * max_marks, 1)

        # Apply negative marking penalty if configured and student score is low
        if negative_marking > 0 and best_sim < 0.20 and len(matched_concepts) == 0:
            raw_marks = max(0.0, round(raw_marks - negative_marking, 1))

        # Rational and review flags
        review_needed = False
        reasons = []

        if matched_alt:
            reasons.append(f"Answer matches configured alternative reference solution (similarity: {best_sim:.2f}).")
        elif best_sim > 0.8 and concept_ratio > 0.7:
            reasons.append("Answer closely reflects the reference answer with key concepts covered.")
        elif best_sim > 0.5:
            reasons.append(f"Answer captures the central idea (similarity: {best_sim:.2f}).")
            if missing_concepts:
                reasons.append(f"Missing essential concepts: {', '.join(missing_concepts)}.")
        else:
            reasons.append(f"Low semantic alignment with reference solution (similarity: {best_sim:.2f}).")
            review_needed = True

        if raw_marks < (0.4 * max_marks) and len(norm_student.split()) > 10:
            reasons.append("Answer contains lengthy explanation with low keyword match; requires teacher check.")
            review_needed = True

        if not semantic_ok:
            reasons.append(
                "Semantic model unavailable - score is based on word overlap only; please review."
            )
            review_needed = True

        rationale = " ".join(reasons)

        return {
            "suggested_marks": min(max_marks, max(0.0, raw_marks)),
            "concepts_identified": matched_concepts,
            "missing_concepts": missing_concepts,
            "semantic_similarity": round(best_sim, 3),
            "rationale": rationale,
            "feedback": rationale,
            "review_needed": review_needed,
            "rubric_scores": rubric_scores,
            "semantic_model": "embedding" if semantic_ok else "word_overlap_fallback"
        }

    @staticmethod
    def _latinize_mcq(text: str, question_type: str) -> str:
        """Map an Arabic option letter answer (أ / (ب) / ج-) to A/B/C so MCQ grading works."""
        t = (text or "").strip()
        core = re.sub(r"^[\(\[]|[\)\]\.\-:]$", "", t).strip()
        if core in ARABIC_MCQ_LETTERS and (question_type.lower() == "mcq" or len(t) <= 4):
            return ARABIC_MCQ_LETTERS[core]
        return text

grading_engine = GradingEngine()
