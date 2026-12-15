"""Evaluate the fine-tuned TrOCR (models/trocr-khatt) on the KHATT test split and write results.json."""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from common import load_khatt
from train_trocr import TrOCRLines, collate, evaluate

out = Path(sys.argv[1] if len(sys.argv) > 1 else "../models/trocr-khatt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
proc = TrOCRProcessor.from_pretrained(out)
model = VisionEncoderDecoderModel.from_pretrained(out).to(device)
data = load_khatt()
te = TrOCRLines(data["test"], proc, False)
te.start_id = model.config.decoder_start_token_id
t0 = time.time()
t_cer, t_wer, pairs = evaluate(model, proc, DataLoader(te, 8, collate_fn=collate), device, dtype, beams=1)
hist = json.loads((out / "history.json").read_text(encoding="utf-8")) if (out / "history.json").exists() else []
res = {"model": "TrOCR (ViT-large encoder + Transformer decoder) fine-tuned on KHATT",
       "test_cer": t_cer, "test_wer": t_wer, "test_lines": len(pairs), "decoding": "greedy",
       "history": hist, "eval_seconds": round(time.time() - t0)}
print("TEST", {k: v for k, v in res.items() if k != "history"}, flush=True)
(out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
(out / "test_samples.txt").write_text("\n".join(f"REF: {r}\nHYP: {h}\n" for r, h in pairs[:40]), encoding="utf-8")
