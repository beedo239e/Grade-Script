"""Class statistics + Excel export endpoints."""
import io

from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.database.session import SessionLocal
from app.main import app
from app.models.entities import EvaluationItem, Submission

client = TestClient(app)


def _make_exam():
    payload = {
        "title": "امتحان تجريبي DL",
        "subject": "Deep Learning",
        "class_or_batch": "Sec 1",
        "questions": [
            {"question_number": 1, "question_label": "س1", "question_text": "عرف فرط التعلم",
             "reference_answer": "حفظ بيانات التدريب", "max_marks": 5},
            {"question_number": 2, "question_label": "Q2", "question_text": "Define CNN",
             "reference_answer": "convolutional neural network", "max_marks": 5},
        ],
    }
    r = client.post("/api/exams", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def test_stats_and_excel_export():
    exam = _make_exam()
    q1, q2 = sorted(exam["questions"], key=lambda q: q["question_number"])
    db = SessionLocal()
    for roll, m1, m2 in [("A1", 5, 4), ("A2", 1, 3), ("A3", 0, 5)]:
        sub = Submission(exam_id=exam["id"], student_roll_no=roll, file_path="x", original_filename="x.pdf",
                         file_type="pdf", status="evaluated")
        db.add(sub); db.commit(); db.refresh(sub)
        for q, m in ((q1, m1), (q2, m2)):
            db.add(EvaluationItem(submission_id=sub.id, question_id=q["id"], suggested_marks=m, approved_marks=m,
                                  max_marks=5, review_needed=(m == 0)))
        db.commit()
    db.close()

    s = client.get(f"/api/exams/{exam['id']}/stats").json()
    assert s["submissions"] == 3
    assert s["mean"] == 6.0
    assert s["hardest_question"]["label"] == "س1"
    assert s["needs_review"] == 1
    assert sum(b["count"] for b in s["distribution"]) == 3

    r = client.get(f"/api/exams/{exam['id']}/grades.xlsx")
    assert r.status_code == 200
    wb = load_workbook(io.BytesIO(r.content))
    rows = list(wb["Grades"].iter_rows(values_only=True))
    assert rows[0][0] == "Roll No." and len(rows) == 4
    assert rows[1][:4] == ("A1", 5, 4, 9)
