"""Model A: CRNN (CNN + BiLSTM) with CTC loss, trained from scratch on KHATT.

    python train_crnn.py --epochs 60 --out ../models/crnn

Arabic is written right-to-left while CTC reads the feature sequence left-to-right,
so every line image is flipped horizontally before it enters the network.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

from common import augment_line, cer, load_khatt, preprocess_line, wer

H = 64


# ------------------------------------------------------------- model ----
class CRNN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 256):
        super().__init__()

        def block(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers

        self.cnn = nn.Sequential(
            *block(1, 64, (2, 2)),        # 32 x W/2
            *block(64, 128, (2, 2)),      # 16 x W/4
            *block(128, 256, None),
            *block(256, 256, (2, 1)),     # 8 x W/4
            *block(256, 384, None),
            *block(384, 384, (2, 1)),     # 4 x W/4
            *block(384, 512, (4, 1)),     # 1 x W/4
            nn.Dropout2d(0.1),
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.25)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):  # x: B,1,H,W
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # B, T, C
        f, _ = self.rnn(f)
        return self.fc(f)  # B, T, n_classes


# -------------------------------------------------------------- data ----
class LineDataset(Dataset):
    def __init__(self, items, vocab, train: bool):
        self.imgs = [np.ascontiguousarray(preprocess_line(im, H)[:, ::-1]) for im, _ in items]  # RTL flip
        self.texts = [t for _, t in items]
        self.vocab = vocab
        self.train = train
        self.widths = [im.shape[1] for im in self.imgs]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        g = self.imgs[i]
        if self.train:
            g = augment_line(g, random.Random())
        label = [self.vocab[c] for c in self.texts[i] if c in self.vocab]
        return g, label, self.texts[i]


class BucketSampler(Sampler):
    """Batches of similar width -> little padding."""

    def __init__(self, widths, batch_size, shuffle):
        self.order = np.argsort(widths)
        self.bs = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = [self.order[i:i + self.bs].tolist() for i in range(0, len(self.order), self.bs)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.order) / self.bs)


def collate(batch):
    w = max(g.shape[1] for g, _, _ in batch)
    w = int(math.ceil(w / 128) * 128)  # few distinct shapes -> no VRAM fragmentation
    x = np.full((len(batch), 1, H, w), 255, np.uint8)
    for i, (g, _, _) in enumerate(batch):
        x[i, 0, :, : g.shape[1]] = g
    x = torch.from_numpy(x).float().div_(255.0).sub_(0.5).div_(0.5)
    targets = torch.tensor([c for _, lab, _ in batch for c in lab], dtype=torch.long)
    target_lens = torch.tensor([len(lab) for _, lab, _ in batch], dtype=torch.long)
    texts = [t for _, _, t in batch]
    return x, targets, target_lens, texts


def greedy_decode(logits, itos):
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for seq in best:
        chars, prev = [], 0
        for k in seq:
            if k != prev and k != 0:
                chars.append(itos[k])
            prev = k
        out.append("".join(chars))
    return out


@torch.no_grad()
def evaluate(model, loader, itos, device):
    model.eval()
    refs, hyps = [], []
    for x, _, _, texts in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        hyps += greedy_decode(logits.float(), itos)
        refs += texts
    return cer(refs, hyps), wer(refs, hyps), list(zip(refs, hyps))


# -------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--out", default="../models/crnn")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop after this many minutes (0 = no limit)")
    args = ap.parse_args()

    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.7)  # CRNN needs far less; leave room for the desktop

    t0 = time.time()
    data = load_khatt()
    print({k: len(v) for k, v in data.items()}, f"loaded in {time.time()-t0:.0f}s", flush=True)

    chars = sorted({c for _, t in data["train"] for c in t})
    itos = ["<blank>"] + chars
    vocab = {c: i for i, c in enumerate(itos)}
    (out / "vocab.json").write_text(json.dumps(itos, ensure_ascii=False), encoding="utf-8")
    print("vocab size:", len(itos), flush=True)

    tr = LineDataset(data["train"], vocab, train=True)
    va = LineDataset(data["validation"], vocab, train=False)
    te = LineDataset(data["test"], vocab, train=False)
    mk = lambda ds, sh: DataLoader(ds, batch_sampler=BucketSampler(ds.widths, args.batch, sh),
                                   collate_fn=collate, num_workers=args.workers, pin_memory=True,
                                   persistent_workers=args.workers > 0)
    tr_dl, va_dl, te_dl = mk(tr, True), mk(va, False), mk(te, False)

    model = CRNN(len(itos)).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_dl), pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, bad, history = 1e9, 0, []
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl, n, t1 = 0.0, 0, time.time()
        for x, tg, tl_, _ in tr_dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            logp = logits.float().log_softmax(-1).permute(1, 0, 2)  # T,B,C
            in_lens = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, tg, in_lens, tl_)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * x.size(0); n += x.size(0)
        v_cer, v_wer, _ = evaluate(model, va_dl, itos, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()  # hand cached blocks back so Windows never spills into shared memory
        history.append({"epoch": ep, "loss": tl / n, "val_cer": v_cer, "val_wer": v_wer})
        mem = torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else 0
        print(f"ep {ep:3d} loss {tl/n:.3f} val CER {v_cer:.4f} WER {v_wer:.4f} ({time.time()-t1:.0f}s, peak VRAM {mem:.2f} GB)", flush=True)
        if v_cer < best:
            best, bad = v_cer, 0
            torch.save({"model": model.state_dict(), "vocab": itos, "height": H}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print("time budget reached", flush=True)
            break

    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    t_cer, t_wer, pairs = evaluate(model, te_dl, itos, device)
    res = {"model": "CRNN-CTC (from scratch)", "test_cer": t_cer, "test_wer": t_wer, "best_val_cer": best,
           "epochs": len(history), "train_minutes": round((time.time() - t_start) / 60, 1), "history": history,
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    print("TEST", res, flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "test_samples.txt").write_text("\n".join(f"REF: {r}\nHYP: {h}\n" for r, h in pairs[:40]), encoding="utf-8")


if __name__ == "__main__":
    main()
