"""Single-command inference script for unseen property addresses.

Usage:
    python3 predict.py --input unseen_addresses.csv --output predictions.csv

Input CSV contract:
    Columns: id, property_address
Output CSV contract:
    Columns: id, categories (preserving every input id in exact order)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from src.preprocessing import normalize_address


def _predict_classical_probs(bundle: dict, model_key: str, raw_texts: list[str]) -> np.ndarray:
    clean_texts = [normalize_address(x) for x in raw_texts]
    Xw = bundle["word_vec"].transform(clean_texts)
    Xc = bundle["char_vec"].transform(clean_texts)
    Xd_raw = bundle["dom_ext"].transform(raw_texts)
    Xd = csr_matrix(bundle["dom_scaler"].transform(Xd_raw) * 0.25)
    X = hstack([Xw, Xc, Xd], format="csr")
    return bundle["models"][model_key].predict_proba(X).astype(np.float32)


def _predict_distilbert_probs(model_dir: Path, raw_texts: list[str], max_length: int = 160, batch_size: int = 64) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    clean_texts = [normalize_address(x) for x in raw_texts]
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(clean_texts), batch_size):
            batch = clean_texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs).astype(np.float32)


def predict_csv(input_path: str, output_path: str, model_dir: str = "best_model") -> None:
    in_path = Path(input_path)
    out_path = Path(output_path)
    mdir = Path(model_dir)

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")
    meta_path = mdir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    classes = meta["classes"]
    model_type = meta["model_type"]

    df = pd.read_csv(in_path, dtype={"id": str}, keep_default_na=False)
    required_cols = {"id", "property_address"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required column(s): {sorted(missing)}")

    raw_texts = df["property_address"].astype(str).tolist()
    if len(raw_texts) == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": [], "categories": []}).to_csv(out_path, index=False)
        return

    if model_type == "classical":
        bundle = joblib.load(mdir / "classical_bundle.joblib")
        probs = _predict_classical_probs(bundle, meta["classical_key"], raw_texts)
    elif model_type == "distilbert":
        probs = _predict_distilbert_probs(
            mdir / "distilbert", raw_texts, max_length=int(meta.get("max_length", 160))
        )
    elif model_type == "ensemble":
        weights = meta["weights"]
        probs = None
        bundle = joblib.load(mdir / "classical_bundle.joblib")
        for key, w in weights.items():
            if key == "distilbert_finetuned":
                p = _predict_distilbert_probs(mdir / "distilbert", raw_texts, max_length=160)
            else:
                p = _predict_classical_probs(bundle, key, raw_texts)
            probs = (w * p) if probs is None else (probs + w * p)
    else:
        raise ValueError(f"Unsupported model_type in metadata.json: {model_type}")

    pred_indices = probs.argmax(axis=1)
    pred_labels = [classes[i] for i in pred_indices]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"id": df["id"], "categories": pred_labels})
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df):,} predictions to {out_path.resolve()} using '{meta['winner_name']}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify unseen property addresses.")
    parser.add_argument("--input", required=True, help="Path to input CSV with columns: id, property_address")
    parser.add_argument("--output", required=True, help="Path to output CSV with columns: id, categories")
    parser.add_argument("--model-dir", default="best_model", help="Directory containing best_model artefacts")
    args = parser.parse_args()
    predict_csv(args.input, args.output, args.model_dir)


if __name__ == "__main__":
    main()

