"""Build a demo exam from real KHATT test-set handwriting (lines the models never trained on).

Outputs (default: <repo>/../demo):
  answer_key_ar.txt        Arabic answer key in the format the app parses
  student_1001_full.pdf    all three answers correct
  student_1002_mixed.pdf   one correct, one wrong answer, one left blank
  student_1003_partial.pdf one wrong, two correct
"""
from __future__ import annotations

import os
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from common import load_khatt  # noqa: E402

PAGE_W, PAGE_H = 1240, 1754  # A4 at 150 dpi


def pick_lines(data, k=6, seed=7):
    """Free-text test lines (not KHATT's repeated fixed paragraph), 7-14 words long."""
    train_counts = Counter(t for _, t in data["train"])
    cands = [(im, t) for im, t in data["test"]
             if train_counts[t] == 0 and 7 <= len(t.split()) <= 14 and im.size[0] > 800]
    random.Random(seed).shuffle(cands)
    seen, out = set(), []
    for im, t in cands:
        if t not in seen:
            out.append((im, t)); seen.add(t)
        if len(out) == k:
            break
    return out


def sheet(answers, path):
    """answers: list of 3 PIL line images or None (blank). One answer per third of the page."""
    page = Image.new("L", (PAGE_W, PAGE_H), 255)
    margin_y, block = int(PAGE_H * 0.05), int(PAGE_H * 0.9 / 3)
    for i, im in enumerate(answers):
        if im is None:
            continue
        im = im.convert("L")
        scale = min(1000 / im.size[0], (block * 0.5) / im.size[1])
        im = im.resize((int(im.size[0] * scale), int(im.size[1] * scale)))
        x = (PAGE_W - im.size[0]) // 2
        y = margin_y + i * block + (block - im.size[1]) // 2
        page.paste(im, (x, y))
    page.convert("RGB").save(path, "PDF", resolution=150)


def main():
    OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "demo"
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_khatt()
    lines = pick_lines(data)
    (q1, t1), (q2, t2), (q3, t3), (w1, _), (w2, _), (w3, _) = lines
    # The KHATT HF mirror stores each line's characters in reverse (visual) order: restore reading order.
    t1, t2, t3 = (t[::-1].strip() for t in (t1, t2, t3))

    key = []
    for n, t in enumerate((t1, t2, t3), 1):
        words = [w for w in t.split() if len(w) > 3][:3]
        key += [f"س{n}: اكتب الإجابة عن السؤال رقم {n}",
                f"الإجابة: {t}",
                "[الدرجة: 5]",
                f"الكلمات المفتاحية: {'، '.join(words)}",
                ""]
    (OUT / "answer_key_ar.txt").write_text("\n".join(key), encoding="utf-8")

    sheet([q1, q2, q3], OUT / "student_1001_full.pdf")
    sheet([q1, w2, None], OUT / "student_1002_mixed.pdf")
    sheet([w1, q2, q3], OUT / "student_1003_partial.pdf")
    print("demo written to", OUT)
    for n, t in enumerate((t1, t2, t3), 1):
        print(f"Q{n}: {t}")


if __name__ == "__main__":
    main()
