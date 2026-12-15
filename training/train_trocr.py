"""Model B: fine-tune an Arabic TrOCR (ViT encoder + Transformer decoder) on KHATT.

    python train_trocr.py --epochs 8 --out ../models/trocr-khatt

Fits a 6 GB laptop GPU: Adafactor optimizer (tiny optimizer state), bf16/fp16 autocast,
gradient checkpointing, batch 4 x 4 accumulation.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.optimization import Adafactor, get_cosine_schedule_with_warmup

from common import augment_line, cer, load_khatt, preprocess_line, wer

BASE = "RayR1/trocr-base-arabic-handwritten"


class TrOCRLines(Dataset):
    def __init__(self, items, processor, train: bool, max_len: int = 128):
        self.imgs = [preprocess_line(im, 96, 2000) for im, _ in items]
        self.texts = [t for _, t in items]
        self.p, self.train, self.max_len = processor, train, max_len
        self.start_id = None

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        g = self.imgs[i]
        if self.train:
            g = augment_line(g, random.Random())
        rgb = Image.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
        pix = self.p(images=rgb, return_tensors="pt").pixel_values[0]
        ids = self.p.tokenizer(self.texts[i], max_length=self.max_len, truncation=True,
                               padding="max_length").input_ids
        if self.start_id is not None and ids and ids[0] == self.start_id:
            ids = ids[1:] + [self.p.tokenizer.pad_token_id]
        ids = [t if t != self.p.tokenizer.pad_token_id else -100 for t in ids]
        return pix, torch.tensor(ids), self.texts[i]


def collate(b):
    return torch.stack([x[0] for x in b]), torch.stack([x[1] for x in b]), [x[2] for x in b]


@torch.no_grad()
def evaluate(model, proc, loader, device, dtype, beams=1, limit=None):
    model.eval()
    refs, hyps = [], []
    for pix, _, texts in loader:
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.type == "cuda"):
            out = model.generate(pix.to(device), max_new_tokens=128, num_beams=beams,
                                 decoder_start_token_id=model.config.decoder_start_token_id,
                                 eos_token_id=model.config.eos_token_id, pad_token_id=model.config.pad_token_id)
        hyps += [h.strip() for h in proc.batch_decode(out, skip_special_tokens=True)]
        refs += texts
        if limit and len(refs) >= limit:
            break
    return cer(refs, hyps), wer(refs, hyps), list(zip(refs, hyps))


def _encoder_layers(encoder):
    """The ViT block list (its attribute path differs between transformers versions)."""
    best = None
    for name, mod in encoder.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.split(".")[-1] in ("layer", "layers", "blocks"):
            if best is None or len(mod) > len(best):
                best = mod
    if best is None:
        raise RuntimeError("could not find the encoder layers")
    return best


def fetch_with_retry(repo_id: str, attempts: int = 8) -> str:
    """Download (and resume) a Hub model, retrying on flaky connections. Returns a local path."""
    from pathlib import Path as _P
    if _P(repo_id).exists():
        return repo_id
    from huggingface_hub import snapshot_download
    for i in range(1, attempts + 1):
        try:
            return snapshot_download(repo_id)
        except Exception as e:  # network drop: wait and resume
            print(f"download attempt {i} failed: {str(e)[:150]}", flush=True)
            time.sleep(min(120, 15 * i))
    raise RuntimeError(f"could not download {repo_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="../models/trocr-khatt")
    ap.add_argument("--val_limit", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop training after this many minutes (0 = no limit)")
    ap.add_argument("--test_beams", type=int, default=4)
    ap.add_argument("--train_encoder_layers", type=int, default=-1,
                    help="-1 = auto (all on GPUs >= 12 GB, last 2 on smaller GPUs); 0 = freeze encoder")
    args = ap.parse_args()

    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        # Never let Windows spill CUDA memory into (slow) shared system RAM: fail loudly instead.
        torch.cuda.set_per_process_memory_fraction(0.85)

    base_path = fetch_with_retry(args.base)
    proc = TrOCRProcessor.from_pretrained(base_path)
    model = VisionEncoderDecoderModel.from_pretrained(base_path)
    tok = proc.tokenizer
    model.config.decoder_start_token_id = model.config.decoder_start_token_id or tok.cls_token_id or tok.bos_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    gc = model.generation_config
    gc.decoder_start_token_id = model.config.decoder_start_token_id
    gc.eos_token_id = model.config.eos_token_id
    gc.pad_token_id = model.config.pad_token_id
    gc.max_new_tokens = 128
    print(f"special tokens: start={gc.decoder_start_token_id} eos={gc.eos_token_id} pad={gc.pad_token_id}", flush=True)
    model.gradient_checkpointing_enable()

    # A 6 GB laptop GPU cannot hold gradients for the whole ~540M-parameter model:
    # freeze the ViT encoder except its last few layers and train the decoder.
    n_enc = args.train_encoder_layers
    if n_enc < 0:
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if device.type == "cuda" else 0
        n_enc = 10**6 if vram >= 12 else 2
    enc_layers = _encoder_layers(model.encoder)
    if n_enc < len(enc_layers):
        for p in model.encoder.parameters():
            p.requires_grad = False
        for layer in enc_layers[len(enc_layers) - n_enc:] if n_enc > 0 else []:
            for p in layer.parameters():
                p.requires_grad = True
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M  trainable {trainable/1e6:.0f}M  "
          f"encoder layers trained: {min(n_enc, len(enc_layers))}/{len(enc_layers)}  dtype {dtype}", flush=True)

    data = load_khatt()
    print({k: len(v) for k, v in data.items()}, flush=True)
    tr = TrOCRLines(data["train"], proc, True)
    va = TrOCRLines(data["validation"], proc, False)
    te = TrOCRLines(data["test"], proc, False)
    for ds_ in (tr, va, te):
        ds_.start_id = model.config.decoder_start_token_id
    print("label example:", tr[0][1][:12].tolist(), flush=True)
    tr_dl = DataLoader(tr, args.batch, shuffle=True, collate_fn=collate, num_workers=args.workers, pin_memory=True)
    va_dl = DataLoader(va, 8, collate_fn=collate, num_workers=args.workers)
    te_dl = DataLoader(te, 8, collate_fn=collate, num_workers=args.workers)

    z_cer, z_wer, _ = evaluate(model, proc, va_dl, device, dtype, limit=args.val_limit)
    print(f"zero-shot val CER {z_cer:.4f} WER {z_wer:.4f}", flush=True)

    opt = Adafactor([p for p in model.parameters() if p.requires_grad], lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False)
    steps = args.epochs * len(tr_dl) // args.accum
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)

    best, history = z_cer, [{"epoch": 0, "val_cer": z_cer, "val_wer": z_wer}]
    t_start, out_of_time = time.time(), False
    model.save_pretrained(out); proc.save_pretrained(out)
    for ep in range(1, args.epochs + 1):
        model.train(); t1, tl, n = time.time(), 0.0, 0
        for step, (pix, labels, _) in enumerate(tr_dl, 1):
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.type == "cuda"):
                loss = model(pixel_values=pix.to(device), labels=labels.to(device)).loss / args.accum
            loss.backward()
            tl += loss.item() * args.accum; n += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
                print(f"  time budget reached at ep {ep} step {step}/{len(tr_dl)}", flush=True)
                out_of_time = True
                break
            if step % 500 == 0 or (ep == 1 and step == 20):
                mem = torch.cuda.memory_reserved() / 2**30 if device.type == "cuda" else 0
                print(f"  ep {ep} step {step}/{len(tr_dl)} loss {tl/n:.3f} VRAM {mem:.2f} GB "
                      f"({(time.time()-t1)/step:.2f}s/step)", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        v_cer, v_wer, _ = evaluate(model, proc, va_dl, device, dtype, limit=args.val_limit)
        history.append({"epoch": ep, "loss": tl / n, "val_cer": v_cer, "val_wer": v_wer})
        mem = torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else 0
        print(f"ep {ep} loss {tl/n:.3f} val CER {v_cer:.4f} WER {v_wer:.4f} ({time.time()-t1:.0f}s, peak VRAM {mem:.2f} GB)", flush=True)
        if v_cer <= best or ep == args.epochs or out_of_time:
            best = min(best, v_cer)
            model.save_pretrained(out); proc.save_pretrained(out)
            print("  saved model", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if out_of_time:
            break

    del opt, sched, model
    if device.type == "cuda":
        torch.cuda.empty_cache()  # free the training copy before loading the saved one
    model = VisionEncoderDecoderModel.from_pretrained(out).to(device)
    t_cer, t_wer, pairs = evaluate(model, proc, te_dl, device, dtype, beams=args.test_beams)
    res = {"model": f"TrOCR fine-tuned from {args.base}", "zero_shot_val_cer": z_cer, "zero_shot_val_wer": z_wer,
           "best_val_cer": best, "test_cer": t_cer, "test_wer": t_wer, "test_beams": args.test_beams,
           "train_minutes": round((time.time() - t_start) / 60, 1), "history": history}
    print("TEST", res, flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "test_samples.txt").write_text("\n".join(f"REF: {r}\nHYP: {h}\n" for r, h in pairs[:40]), encoding="utf-8")


if __name__ == "__main__":
    main()
