"""Step 1: explore KHATT sources and test the Arabic TrOCR starting checkpoint.

Run on Kaggle (GPU + Internet on):
    !python 01_explore.py
"""
import subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jiwer", "datasets"], check=False)

import torch
from datasets import load_dataset
import jiwer

print("GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

SOURCES = ["johnlockejrr/KHATT_v1.0_dataset", "benhachem/KHATT"]
loaded = {}
for name in SOURCES:
    try:
        ds = load_dataset(name)
        loaded[name] = ds
        print("\n=====", name, "=====")
        print(ds)
        split = list(ds.keys())[0]
        ex = ds[split][0]
        for k, v in ex.items():
            if k == "image":
                print("  image size:", v.size, v.mode)
            else:
                print(f"  {k}: {str(v)[:120]}")
    except Exception as e:
        print("FAILED", name, repr(e)[:300])

# Test the starting checkpoint on a few validation lines
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

CKPT = "RayR1/trocr-base-arabic-handwritten"
dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = TrOCRProcessor.from_pretrained(CKPT)
model = VisionEncoderDecoderModel.from_pretrained(CKPT).to(dev).eval()
print("\nTokenizer vocab size:", len(proc.tokenizer))
print("Arabic tokenization test:", proc.tokenizer.tokenize("ذهب الطالب إلى الجامعة")[:20])

name = SOURCES[0] if SOURCES[0] in loaded else next(iter(loaded))
ds = loaded[name]
split = "validation" if "validation" in ds else ("test" if "test" in ds else list(ds.keys())[0])
text_key = next(k for k in ds[split].features if k != "image")
refs, hyps = [], []
t0 = time.time()
for i in range(min(50, len(ds[split]))):
    ex = ds[split][i]
    pix = proc(images=ex["image"].convert("RGB"), return_tensors="pt").pixel_values.to(dev)
    with torch.no_grad():
        out = model.generate(pix, max_new_tokens=128)
    hyps.append(proc.batch_decode(out, skip_special_tokens=True)[0])
    refs.append(ex[text_key])
print(f"\nZero-shot {CKPT} on {name}/{split} (50 lines, {time.time()-t0:.1f}s)")
print("CER:", round(jiwer.cer(refs, hyps), 4), " WER:", round(jiwer.wer(refs, hyps), 4))
for r, h in list(zip(refs, hyps))[:5]:
    print("REF:", r)
    print("HYP:", h)
    print("-")
