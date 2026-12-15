# Grade Script — Arabic + English handwritten exam grading

An assistant for professors and teaching assistants. Upload the answer key, scan the students' answer sheets, and the system reads the handwriting, matches each answer to its question, suggests a mark with reasons, and leaves the final decision to the teacher.

> **Credit.** This project builds on [GGit47/Grade-Script](https://github.com/GGit47/Grade-Script) (FastAPI + React, English TrOCR). The original repository has no license file. This fork adds Arabic handwriting recognition trained on KHATT, plus the other changes listed below.

## What this fork adds

| Area | Change |
|---|---|
| **Deep learning** | Two Arabic handwriting models trained on **KHATT** and compared: a CRNN (CNN + BiLSTM + CTC) trained from scratch, and a fine-tuned TrOCR (ViT encoder + Transformer decoder). See [`training/`](training/). |
| OCR | Splits each answer region into lines before recognition. TrOCR reads one line at a time; the original fed it whole multi-line regions. |
| OCR | Arabic and English models run side by side. In `auto` mode each line keeps the more confident reading, so mixed answers work. |
| OCR | Uses a **real confidence score** (mean token probability) in place of the hard-coded `0.85`. Low-confidence answers are flagged for the teacher. |
| Grading | **Bug fix:** the original app never loaded its semantic model outside the tests, so it graded by word overlap alone. The model now loads on first use, and the teacher is warned whenever the system falls back to word overlap. |
| Grading | Multilingual semantic model (`paraphrase-multilingual-MiniLM-L12-v2`) for Arabic and English. |
| Grading | Arabic normalization: tashkeel, أ/إ/آ, ة/ه, ى/ي, Arabic digits and punctuation, and keyword matching that ignores the definite article ال. Also adds Arabic stop-words. |
| Grading | MCQ answers written with Arabic option letters (أ / ب / ج / د). |
| Reports | The PDF report renders Arabic correctly (connected letters, right-to-left, correct line wrapping). |
| For TAs | New **Results** page per exam: average, pass rate, score distribution, average per question, hardest question. |
| For TAs | **Excel export** of the whole class's grades (one column per question, plus a statistics sheet). |
| UI | Every text field and paragraph takes its direction from its content, so Arabic, English and mixed text display correctly. |

## Run it

```bash
# backend
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload          # http://127.0.0.1:8000

# frontend
cd frontend
npm install && npm run dev             # http://127.0.0.1:5173
```

Environment variables (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `GRADESCRIPT_OCR_LANG` | `auto` | `auto`, `ar` or `en` |
| `GRADESCRIPT_AR_ENGINE` | `trocr` | `trocr` or `crnn` (whichever scored better on KHATT) |
| `GRADESCRIPT_AR_OCR` | `models/trocr-khatt` if present | Arabic TrOCR path or Hugging Face id |
| `GRADESCRIPT_AR_CRNN` | `models/crnn/best.pt` | CRNN checkpoint |
| `GRADESCRIPT_EMBEDDER` | multilingual MiniLM | Sentence-transformer used for grading |

## Tests

```bash
cd backend && python -m pytest tests -q
```
