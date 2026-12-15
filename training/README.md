# Arabic handwriting training (KHATT)

| Script | What it does |
|---|---|
| `01_explore.py` | Loads KHATT, prints its structure, zero-shot test of the starting TrOCR checkpoint |
| `train_crnn.py` | **Model A** – CNN + BiLSTM + CTC trained from scratch (Arabic lines are flipped so CTC reads right-to-left text in order) |
| `train_trocr.py` | **Model B** – fine-tunes `RayR1/trocr-base-arabic-handwritten` (ViT encoder + Transformer decoder); fits a 6 GB GPU with Adafactor + gradient checkpointing |
| `common.py` | Data loading, Arabic text normalization, OpenCV preprocessing, dot-safe augmentation, CER/WER |

Outputs go to `models/crnn/` and `models/trocr-khatt/` (`results.json`, `history.json`, `test_samples.txt`).
