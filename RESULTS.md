# Results: Arabic handwriting recognition on KHATT

Hardware: one laptop **NVIDIA RTX 3060 Laptop GPU (6 GB)**. Data: KHATT line images (Hugging Face mirror `johnlockejrr/KHATT_v1.0_dataset`): **4,672 train / 963 validation / 1,038 test** lines, 1,000 different writers.

| Model | Training | Test CER ↓ | Test WER ↓ |
|---|---|---|---|
| TrOCR (`RayR1/trocr-base-arabic-handwritten`), no fine-tuning | none | ≈ 93% (validation) | ≈ 99% (validation) |
| **TrOCR fine-tuned on KHATT (ours)** | 1 epoch, 8 min | **11.9%** | **32.3%** |
| CRNN (CNN + BiLSTM + CTC) from scratch (ours) | 5 epochs, 4 min | 94.1% | 96.1% |

CER and WER are measured on all 1,038 test lines, which the models never saw during training, using greedy decoding. On validation, the fine-tuned TrOCR reaches 9.2% CER and 26.8% WER.

## What the numbers mean

- **Fine-tuning a pretrained Transformer is what works.** After one epoch (8 minutes) the character error rate fell from 93% to 12%. Published KHATT systems report about 6–11% CER after hours of training, so this is already in that range.
- **The ready-made checkpoint's 93% is partly a label-order effect.** The KHATT mirror stores each line's characters in reverse (visual) order, and the pretrained model writes them in reading order. Fine-tuning taught the model the dataset's order. The app reverses the model's output back to reading order, driven by `models/trocr-khatt/gradescript.json`.
- **CRNN from scratch needs far more training.** With no pretraining and only 4 minutes of training it has barely started converging (loss 5.2 → 2.7). It is kept as the from-scratch baseline. Running `train_crnn.py` without `--max_minutes` trains it fully.

## Setup details

| | TrOCR | CRNN |
|---|---|---|
| Parameters | 537M (258M trained: decoder + last 2 of 24 ViT encoder layers) | 8.1M (all) |
| Optimizer | Adafactor, lr 4e-5, cosine schedule, bf16 autocast, gradient checkpointing | AdamW, OneCycle lr 2e-3, fp16 autocast |
| Batch | 2 × 8 gradient accumulation | 12 |
| Augmentation | dot-safe: ±2° rotation, shear, stroke width, blur, contrast, noise, horizontal stretch | same |
| Peak VRAM | 3.8 GB | 4.1 GB |

## Engineering problems solved on a 6 GB Windows laptop

1. **Windows silently spilled CUDA memory into shared RAM**, so each epoch was slower than the last (149 s → 864 s). Fixed by capping PyTorch's memory, using fixed-width padding buckets and releasing cached memory each epoch.
2. **The checkpoint's generation config marks `[CLS]` (the start token) as end-of-sequence**, so generation stopped immediately and returned empty text. Fixed by setting start = `[CLS]` (2), end = `[SEP]` (3), pad = `[PAD]` (0), and removing the start token from the labels.
3. **The model is too large to train fully in 6 GB.** Fixed by freezing all but the last two encoder layers (detected automatically from the GPU's memory size).

Reproduce: `training/train_trocr.py`, `training/train_crnn.py`, `training/eval_trocr.py`.
