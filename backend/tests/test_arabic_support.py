"""Arabic / mixed-language support (runs without downloading any model)."""
from app.services.grading.engine import grading_engine
from app.services.text.arabic import (
    content_words,
    contains_concept,
    detect_script,
    normalize_mixed,
)


def test_normalization_unifies_common_ocr_confusions():
    assert normalize_mixed("أَحْمَد ذهبَ إلى المدرسةِ،") == "احمد ذهب الي المدرسه"
    assert normalize_mixed("رقم ٣٤ — CPU!") == "رقم 34 cpu"


def test_detect_script():
    assert detect_script("الشبكة العصبية") == "ar"
    assert detect_script("neural network") == "en"
    assert detect_script("الـ CNN بتستخدم convolution layers") == "mixed"


def test_keywords_match_with_and_without_definite_article():
    student = normalize_mixed("يحدث فرط تعلم عندما يحفظ النموذج بيانات التدريب")
    assert contains_concept(student, "النموذج")
    assert contains_concept(student, "نموذج")
    assert contains_concept(student, "التدريب")
    assert not contains_concept(student, "التعميم")


def test_reference_keywords_skip_arabic_stopwords():
    words = content_words("هو أن يحفظ النموذج بيانات التدريب في الذاكرة")
    assert "في" not in words and "هو" not in words
    assert "نموذج" in words


def test_arabic_mcq_letters_are_graded():
    res = grading_engine.evaluate_answer("(ب)", "ب", 2.0, question_type="mcq")
    assert res["suggested_marks"] == 2.0
    res = grading_engine.evaluate_answer("ج", "B", 2.0, question_type="mcq")
    assert res["suggested_marks"] == 0.0


def test_arabic_answer_gets_partial_credit_from_concepts():
    res = grading_engine.evaluate_answer(
        student_text="فرط التعلم هو ان النموذج يحفظ بيانات التدريب ولا يعمم",
        reference_text="فرط التعلم يحدث عندما يحفظ النموذج بيانات التدريب فيفشل في التعميم على بيانات جديدة",
        max_marks=5.0,
        essential_keywords_str="النموذج، بيانات التدريب، التعميم",
    )
    assert res["suggested_marks"] > 0
    assert "النموذج" in res["concepts_identified"]


def test_fallback_is_flagged_for_teacher_review():
    if grading_engine._embedder_loaded:
        return  # only meaningful when the semantic model could not be loaded
    res = grading_engine.evaluate_answer("some answer text here", "reference answer text", 3.0)
    assert res["review_needed"] is True
    assert res["semantic_model"] == "word_overlap_fallback"
