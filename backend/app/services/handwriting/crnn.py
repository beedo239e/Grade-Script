"""CRNN (CNN + BiLSTM + CTC) Arabic line recognizer trained by training/train_crnn.py."""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 256):
        super().__init__()

        def block(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers

        self.cnn = nn.Sequential(
            *block(1, 64, (2, 2)), *block(64, 128, (2, 2)), *block(128, 256, None),
            *block(256, 256, (2, 1)), *block(256, 384, None), *block(384, 384, (2, 1)),
            *block(384, 512, (4, 1)), nn.Dropout2d(0.1),
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.25)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)
        f, _ = self.rnn(f)
        return self.fc(f)


class CRNNRecognizer:
    def __init__(self, ckpt_path: str, device: str):
        ck = torch.load(ckpt_path, map_location=device)
        self.itos = ck["vocab"]
        self.height = ck.get("height", 64)
        self.model = CRNN(len(self.itos)).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.device = device

    def _prep(self, gray: np.ndarray) -> torch.Tensor:
        h, w = gray.shape
        new_w = int(min(1600, max(16, round(w * self.height / max(h, 1)))))
        g = cv2.resize(gray, (new_w, self.height), interpolation=cv2.INTER_AREA)
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
        g = np.ascontiguousarray(g[:, ::-1])  # right-to-left script -> flip, as in training
        pad_w = int(math.ceil(g.shape[1] / 4) * 4)
        x = np.full((1, 1, self.height, pad_w), 255, np.uint8)
        x[0, 0, :, : g.shape[1]] = g
        return torch.from_numpy(x).float().div_(255.0).sub_(0.5).div_(0.5).to(self.device)

    @torch.no_grad()
    def recognize(self, gray: np.ndarray) -> tuple[str, float]:
        probs = self.model(self._prep(gray)).softmax(-1)[0]  # T, C
        conf, idx = probs.max(-1)
        chars, kept, prev = [], [], 0
        for k, c in zip(idx.tolist(), conf.tolist()):
            if k != prev and k != 0:
                chars.append(self.itos[k])
                kept.append(c)
            prev = k
        confidence = float(np.mean(kept)) if kept else 0.0
        return "".join(chars), confidence
