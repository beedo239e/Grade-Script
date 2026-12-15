import os
import datetime
from typing import Dict, Any

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


_AR_FONT = None
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]


def _arabic_font() -> str:
    """Register a TTF that has Arabic glyphs (Helvetica has none). Falls back to Helvetica."""
    global _AR_FONT
    if _AR_FONT:
        return _AR_FONT
    _AR_FONT = "Helvetica"
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        for path in _FONT_CANDIDATES:
            if os.path.exists(path):
                pdfmetrics.registerFont(TTFont("GSArabic", path))
                _AR_FONT = "GSArabic"
                break
    except Exception:
        pass
    return _AR_FONT


def _wrap_logical(line: str, width: int) -> list:
    words, out, cur = line.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out or [""]


def _rtl(text: str, width: int = 30) -> str:
    """Shape Arabic (connected letters, right-to-left), wrap it ourselves, then escape for ReportLab.

    ReportLab wraps after bidi reordering, which would put the first Arabic words on the last line,
    so Arabic text is wrapped in logical order first and every visual line is emitted with <br/>.
    """
    from xml.sax.saxutils import escape
    text = str(text or "")
    if not any("\u0600" <= ch <= "\u06FF" for ch in text):
        return escape(text).replace("\n", "<br/>")
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        lines = [w for line in text.split("\n") for w in _wrap_logical(line, width)]
        return "<br/>".join(escape(get_display(arabic_reshaper.reshape(l))) for l in lines)
    except Exception:
        return escape(text).replace("\n", "<br/>")


def generate_pdf_report(submission_data: Dict[str, Any], output_path: str) -> str:
    """
    Builds a professional, cleanly styled evaluation PDF report.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not REPORTLAB_AVAILABLE:
        # Generate clean text report fallback
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("GRADE SCRIPT EVALUATION REPORT\n")
            f.write(f"Exam: {submission_data.get('exam_title')}\n")
            f.write(f"Student Roll No: {submission_data.get('student_roll_no')}\n")
            f.write(f"Final Score: {submission_data.get('approved_total')} / {submission_data.get('total_max_marks')}\n")
        return output_path

    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubTitleStyle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=12,
    )
    body_bold = ParagraphStyle("BodyBold", parent=styles["Normal"], fontSize=9, fontName="Helvetica-Bold")
    table_cell = ParagraphStyle("TableCell", parent=styles["Normal"], fontSize=8.5, leading=11,
                                fontName=_arabic_font())

    story = []

    # Title Banner
    story.append(Paragraph("Grade Script — Evaluation Report", title_style))
    story.append(Paragraph("Deep Learning-Powered Handwriting & AI-Assisted Assessment", subtitle_style))
    story.append(Spacer(1, 8))

    # Metadata Table
    exam_title = submission_data.get("exam_title", "N/A")
    subject = submission_data.get("subject", "N/A")
    roll_no = submission_data.get("student_roll_no", "N/A")
    eval_date = datetime.datetime.now().strftime("%B %d, %Y - %H:%M")
    approved_total = submission_data.get("approved_total", 0.0)
    max_total = submission_data.get("total_max_marks", 0.0)
    percentage = (approved_total / max_total * 100) if max_total > 0 else 0.0

    meta_data = [
        [Paragraph("<b>Exam:</b>", body_bold), Paragraph(_rtl(exam_title), table_cell),
         Paragraph("<b>Student Roll No:</b>", body_bold), Paragraph(_rtl(roll_no), table_cell)],
        [Paragraph("<b>Subject:</b>", body_bold), Paragraph(_rtl(subject), table_cell),
         Paragraph("<b>Date Evaluated:</b>", body_bold), Paragraph(eval_date, table_cell)],
        [Paragraph("<b>Final Score:</b>", body_bold), Paragraph(f"<b>{approved_total:.1f} / {max_total:.1f}</b>", body_bold),
         Paragraph("<b>Percentage:</b>", body_bold), Paragraph(f"<b>{percentage:.1f}%</b>", body_bold)],
    ]

    t_meta = Table(meta_data, colWidths=[90, 170, 110, 160])
    t_meta.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 16))

    # Questions Breakdown
    story.append(Paragraph("<b>Question-by-Question Evaluation Breakdown</b>", styles["Heading3"]))
    story.append(Spacer(1, 6))

    q_table_data = [
        [
            Paragraph("<b>Q#</b>", body_bold),
            Paragraph("<b>Question & Reference Solution</b>", body_bold),
            Paragraph("<b>Student Answer & Transcription</b>", body_bold),
            Paragraph("<b>Rationale & Rubric Breakdown</b>", body_bold),
            Paragraph("<b>AI Marks</b>", body_bold),
            Paragraph("<b>Approved Marks</b>", body_bold),
        ]
    ]

    for item in submission_data.get("items", []):
        q_label = item.get("question_label") or f"Q{item.get('question_number', '-')}"
        q_text = _rtl(item.get("question_text", ""))
        ref_text = _rtl(item.get("reference_answer", ""))
        student_ans = _rtl(item.get("transcribed_answer", ""))
        rationale = _rtl(item.get("rationale", ""))
        sug_m = item.get("suggested_marks", 0.0)
        app_m = item.get("approved_marks", 0.0)
        max_m = item.get("max_marks", 0.0)

        # Rubric scores breakdown if available
        rubric_note = ""
        r_scores = item.get("rubric_scores", [])
        if r_scores:
            points_text = "<br/><b>Rubric Breakdown:</b><br/>" + "<br/>".join([
                f"• {_rtl(r.get('criterion', ''))}: {r.get('awarded_marks', 0)}/{r.get('max_marks', 0)} marks"
                for r in r_scores
            ])
            rubric_note = points_text

        q_table_data.append([
            Paragraph(_rtl(q_label), table_cell) if any("\u0600" <= ch <= "\u06FF" for ch in str(q_label))
            else Paragraph(f"<b>{q_label}</b>", body_bold),
            Paragraph(f"<b>Q:</b> {q_text}<br/><br/><b>Ref:</b> {ref_text}", table_cell),
            Paragraph(student_ans if student_ans else "<i>[No answer detected / Unanswered]</i>", table_cell),
            Paragraph(f"{rationale}{rubric_note}", table_cell),
            Paragraph(f"{sug_m:.1f} / {max_m:.1f}", table_cell),
            Paragraph(f"<b>{app_m:.1f} / {max_m:.1f}</b>", body_bold),
        ])

    t_questions = Table(q_table_data, colWidths=[38, 140, 135, 130, 42, 45])
    t_questions.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563eb")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_questions)
    story.append(Spacer(1, 16))

    # Verification Signoff
    signoff_data = [
        [Paragraph("<b>Status:</b> Teacher Approved & Finalized", body_bold),
         Paragraph("<b>Evaluator Signature:</b> ___________________________", body_bold)]
    ]
    t_signoff = Table(signoff_data, colWidths=[265, 265])
    t_signoff.setStyle(TableStyle([
        ("TOPPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(t_signoff)

    doc.build(story)
    return output_path
