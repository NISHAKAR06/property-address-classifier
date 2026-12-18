---
noteId: "aef66710fb0811f190dc3dacb37fcf64"
tags: []

---

# Data Directory

- The original training dataset **`train_dataset - train_dataset.csv.csv`** (`10,032` rows) is kept untouched at the repository root. All training scripts auto-detect either `train_dataset.csv` or `train_dataset - train_dataset.csv.csv` (or accept `--input <path>`).
- **`sample_unseen_addresses.csv`** is a small synthetic demo file containing noisy Unicode (Cyrillic/Greek homoglyphs, zero-width chars, fullwidth digits, `U+FFFD`), clean addresses, and blank rows for quick inference testing:

```bash
python3 predict.py --input data/sample_unseen_addresses.csv --output predictions.csv
```

## Expected Test CSV Contract
| Column | Type | Description |
| --- | --- | --- |
| `id` | `str` / `int` | Unique identifier preserved in exact order |
| `property_address` | `str` | Raw (possibly noisy) property address text |

Output CSV contains columns: `id, categories`.
