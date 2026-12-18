# Property Address Classifier

> **Executive Summary:** End-to-end NLP classification system that categorizes **noisy, Unicode-corrupted real-world property addresses** into 5 classes (`flat`, `houseorplot`, `landparcel`, `commercial unit`, `others`), achieving **`89.99%` Accuracy** and **`0.8851` Macro F1** using a calibrated ensemble of **LinearSVC (word + char TF-IDF + domain features)** and **fine-tuned DistilBERT**.

---

## Evaluation Checklist — Where to Find Everything

| Assessment Requirement | Where It Lives | What It Shows |
| --- | --- | --- |
| **Inference CLI (I/O Contract)** | [`predict.py`](predict.py) | Single command: `id, property_address` → `id, categories` (preserves every `id`) |
| **Full Methodology & Report** | [`approach.txt`](approach.txt) | Plain-text report covering preprocessing, modeling, NN diagnostics & error analysis |
| **Raw-Text Noise Audit & Cleaning** | [`src/preprocessing.py`](src/preprocessing.py) & [`src/eda.py`](src/eda.py) | Removes zero-width chars, folds fullwidth digits (`NFKC`), maps Cyrillic/Greek homoglyphs, fixes `U+FFFD` |
| **Multi-Model Experiments** | [`src/train_classical.py`](src/train_classical.py) & [`src/train_nn.py`](src/train_nn.py) | Compares Linear models, LightGBM, PyTorch MLP & fine-tuned DistilBERT |
| **Model Comparison Table & Plot** | [`reports/metrics/model_comparison.csv`](reports/metrics/model_comparison.csv) & [`reports/figures/model_comparison.png`](reports/figures/model_comparison.png) | Apples-to-apples Macro F1, Precision, Recall & Accuracy across all 7 models |
| **Classification Report** | [`reports/metrics/classification_report_best.txt`](reports/metrics/classification_report_best.txt) | Per-class Precision, Recall, F1 & Support for the winning ensemble |
| **Confusion Matrix** | [`reports/figures/confusion_matrix_best.png`](reports/figures/confusion_matrix_best.png) | Side-by-side raw counts and row-normalized confusion matrix |
| **Neural Network Learning Curves** | [`reports/figures/nn_mlp_learning_curves.png`](reports/figures/nn_mlp_learning_curves.png) & [`reports/figures/distilbert_learning_curves.png`](reports/figures/distilbert_learning_curves.png) | Training/Validation Accuracy & Loss per epoch + overfitting analysis in [`approach.txt`](approach.txt) |
| **Error Analysis** | [`reports/metrics/error_analysis_summary.txt`](reports/metrics/error_analysis_summary.txt) & [`reports/metrics/error_analysis.csv`](reports/metrics/error_analysis.csv) | Top confusion pairs, highest-confidence errors & actionable improvements |
| **Saved Model & Artefacts** | [`best_model/`](best_model/) | `metadata.json`, `classical_bundle.joblib`, `distilbert/`, `mlp_state.pt` |
| **Ready-to-Run Sample Input** | [`data/sample_unseen_addresses.csv`](data/sample_unseen_addresses.csv) | Small CSV with homoglyphs, zero-width chars, fullwidth digits & blank rows |

---

## 1. What I Did (Approach Overview)

1. **Inspected raw text before modeling** ([`src/eda.py`](src/eda.py))
   - Dataset: `10,032` rows, `0` nulls, moderately imbalanced (`flat`: `34.5%`, `houseorplot`: `30.4%`, `others`: `12.9%`, `commercial unit`: `11.5%`, `landparcel`: `10.7%`).
   - Found **`231,343` non-ASCII character occurrences (`46` unique)**: zero-width characters (`\u200b`, `\u200c`, `\u200d`), Cyrillic/Greek homoglyphs (`а`, `о`, `і`, `е`, `Ν`, `Ѕ`, etc.), fullwidth digits (`０`–`９`), `U+FFFD` corruption, and smart punctuation.
   - **Key insight:** Standard `NFKC` does *not* fold cross-script homoglyphs. After building an explicit confusable mapping table and stripping zero-width chars directly (rejoining split words), non-ASCII noise dropped from **`231,343` → `0`**, revealing **`34` hidden duplicate addresses** that looked unique before cleaning!
2. **Engineered multi-granularity features** ([`src/preprocessing.py`](src/preprocessing.py))
   - Word TF-IDF `(1, 2)` + Character TF-IDF (`char_wb`, `(3, 5)`) to survive mid-word spaces and OCR typos.
   - `DomainFeatureExtractor`: raw noise counts, length/digit ratios, Indian PIN code & area-unit flags, category keyword counts/shares, and leading-token cues. All fitted strictly on training folds/splits.
3. **Trained and compared 3 model families** (5-fold Stratified CV + shared 80/20 validation split):
   - Classical linear models (`LogisticRegression`, calibrated `LinearSVC`, `SGDClassifier`)
   - Gradient-boosted trees (`LightGBM` on `TruncatedSVD` + domain features)
   - GPU neural networks (`PyTorch ResidualTextMLP` and fine-tuned `distilbert-base-uncased`)
4. **Selected & validated the best model** ([`src/evaluate.py`](src/evaluate.py)):
   - A calibrated soft-voting ensemble (**60% LinearSVC + 40% DistilBERT**) beat every individual model on both Macro F1 and Accuracy.
   - Audited errors and verified the single-command `predict.py` CLI end-to-end.

---

## 2. Results Summary

### Validation Performance (Shared 80/20 Stratified Split, `n = 2,007`)

| Model | Family | Val Macro F1 | Val Weighted F1 | Val Accuracy | 5-Fold CV Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| **`ensemble_tfidf_linear_svc_distilbert_40`** ⭐ | Ensemble | **`0.8851`** | **`0.9001`** | **`0.8999`** | — |
| `distilbert_finetuned` | Transformer (GPU) | `0.8790` | `0.8948` | `0.8939` | — |
| `pytorch_tfidf_mlp` | Neural Net (GPU) | `0.8693` | `0.8855` | `0.8854` | — |
| `tfidf_logreg` | Linear | `0.8626` | `0.8803` | `0.8794` | `0.8546` |
| `tfidf_sgd_log` | Linear | `0.8610` | `0.8803` | `0.8799` | `0.8587` |
| `tfidf_linear_svc` | Linear | `0.8583` | `0.8785` | `0.8789` | `0.8649` |
| `lgbm_svd_domain` | GBDT | `0.8578` | `0.8758` | `0.8754` | `0.8496` |

### Per-Class Performance (Winning Ensemble)

| Category | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `flat` | `0.9420` | `0.9380` | `0.9400` | `693` |
| `commercial unit` | `0.9457` | `0.9048` | `0.9248` | `231` |
| `houseorplot` | `0.8947` | `0.9049` | `0.8998` | `610` |
| `landparcel` | `0.8848` | `0.7897` | `0.8346` | `214` |
| `others` | `0.7847` | `0.8726` | `0.8263` | `259` |
| **Overall Accuracy** | | | **`0.8999`** | **`2,007`** |
| **Macro Avg** | **`0.8904`** | **`0.8820`** | **`0.8851`** | **`2,007`** |

### Key Error Analysis Findings
- **Top confusion:** `landparcel` ↔ `houseorplot` (`50` errors total) due to overlapping terminology (`plot`, `sqmtr`, `mouza`, `tehsil`) and typos (`khassra`, `la ndextent`).
- **Likely label noise:** Several highest-confidence mismatches appear mislabeled in the raw data (e.g., `"house no.58, star enclave..."` labeled `flat`; `"flatno 275 w ing b 4th floor mumbai"` labeled `others`).
- **NN Overfitting Check:**
  - `PyTorch MLP`: mild overfitting after epoch 3 (train acc → `99.7%`, val loss `0.606` → `0.673`), mitigated by dropout (`0.5`), weight decay, label smoothing, and best-F1 checkpointing (epoch `11`).
  - `DistilBERT`: val loss bottoms at epoch 2 (`0.392`) while Macro F1 improves through epoch 5 (`0.8790`). Soft-voting with calibrated `LinearSVC` improves calibration and Macro F1 (`0.8851`).

---

## 3. How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```
*(Or using `uv`: `uv venv .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt`)*

### Run Inference (Exact Contract)
```bash
python3 predict.py --input unseen_addresses.csv --output predictions.csv
```
- **Input CSV columns:** `id, property_address`
- **Output CSV columns:** `id, categories` (preserves every input `id` in exact order)
- **Quick test on the included noisy demo file:**
  ```bash
  python3 predict.py --input data/sample_unseen_addresses.csv --output predictions.csv
  ```

### Reproduce Full Training & Evaluation
```bash
python3 -m src.eda               # Generates EDA summary & noise/class plots
python3 -m src.train_classical   # 5-fold CV for Linear models + LightGBM
python3 -m src.train_nn          # GPU PyTorch MLP + DistilBERT fine-tuning
python3 -m src.evaluate          # Comparison, ensemble, confusion matrix & error analysis
```
*(Training scripts auto-detect `train_dataset.csv` or `train_dataset - train_dataset.csv.csv`, or accept `--input <path>`.)*

---

## 4. Repository Structure

```text
property-address-classifier/
├── README.md                              # Executive overview & reviewer guide
├── approach.txt                           # Detailed plain-text methodology report
├── requirements.txt                       # Python dependencies
├── predict.py                             # Single-command inference CLI
├── train_dataset - train_dataset.csv.csv  # Original dataset (untouched)
├── data/
│   ├── README.md                          # Dataset & test CSV contract
│   └── sample_unseen_addresses.csv        # Ready-to-run noisy Unicode demo input
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                   # Unicode cleaner + DomainFeatureExtractor
│   ├── eda.py                             # Data & Unicode noise audit
│   ├── train_classical.py                 # 5-fold CV: Linear models & LightGBM
│   ├── train_nn.py                        # GPU PyTorch MLP & DistilBERT fine-tuning
│   └── evaluate.py                        # Model comparison, ensemble & error analysis
├── best_model/
│   ├── metadata.json                      # Winning ensemble config & class order
│   ├── classical_bundle.joblib            # Vectorizers, scaler, label encoder, linear models
│   ├── distilbert/                        # Fine-tuned DistilBERT weights & tokenizer
│   └── mlp_state.pt                       # Best PyTorch MLP weights
└── reports/
    ├── figures/                           # All plots (*.png)
    │   ├── class_distribution.png
    │   ├── unicode_noise_summary.png
    │   ├── model_comparison.png
    │   ├── confusion_matrix_best.png
    │   ├── nn_mlp_learning_curves.png
    │   └── distilbert_learning_curves.png
    ├── metrics/                           # Tables, reports & error analysis
    │   ├── eda_summary.json
    │   ├── classical_results.json
    │   ├── nn_results.json
    │   ├── model_comparison.csv
    │   ├── classification_report_best.txt
    │   ├── error_analysis.csv
    │   └── error_analysis_summary.txt
    └── cache/                             # Saved split indices & probability arrays
        ├── split_indices.npz
        ├── classical_oof_probs.npz
        ├── classical_val_probs.npz
        └── nn_val_probs.npz
```
