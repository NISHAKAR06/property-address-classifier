"""Compare all models, evaluate ensemble, generate confusion matrix & error analysis, and write best_model/metadata.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from src.preprocessing import normalize_address, resolve_dataset_path


def _metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 5),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 5),
    }


def run_evaluation(input_path: str | None = None, output_dir: str = "reports") -> dict:
    data_path = resolve_dataset_path(input_path)
    out = Path(output_dir)
    fig_dir = out / "figures"
    met_dir = out / "metrics"
    cache_dir = out / "cache"
    for d in (fig_dir, met_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    best_dir = Path("best_model")

    df = pd.read_csv(data_path)
    split = np.load(cache_dir / "split_indices.npz", allow_pickle=True)
    va_idx = split["val_idx"]
    classes = split["classes"].tolist()

    classical_res = json.loads((met_dir / "classical_results.json").read_text(encoding="utf-8"))
    classical_val = np.load(cache_dir / "classical_val_probs.npz")
    y_val = classical_val["y_val"]

    probs_map = {k: classical_val[k] for k in classical_val.files if k != "y_val"}

    nn_path = cache_dir / "nn_val_probs.npz"
    nn_res = {}
    if nn_path.exists():
        nn_val = np.load(nn_path)
        for k in nn_val.files:
            if k != "y_val":
                probs_map[k] = nn_val[k]
        nn_res = json.loads((met_dir / "nn_results.json").read_text(encoding="utf-8"))

    # Evaluate individual models on shared 80/20 validation split
    rows = []
    for name, probs in probs_map.items():
        m = _metrics(y_val, probs.argmax(axis=1))
        cv_f1 = classical_res["cv_5fold"].get(name, {}).get("macro_f1", None)
        rows.append({
            "model": name,
            "val_macro_f1": m["macro_f1"],
            "val_weighted_f1": m["weighted_f1"],
            "val_accuracy": m["accuracy"],
            "val_precision": m["macro_precision"],
            "val_recall": m["macro_recall"],
            "cv_5fold_macro_f1": round(cv_f1, 5) if cv_f1 is not None else None,
        })

    # Candidate soft-voting ensemble: best linear + DistilBERT (if present) or MLP
    bundle = joblib.load(best_dir / "classical_bundle.joblib")
    best_linear_name = bundle["best_linear_name"]
    ens_candidates = []
    if best_linear_name in probs_map and "distilbert_finetuned" in probs_map:
        for w_bert in [0.4, 0.5, 0.6, 0.7]:
            p = w_bert * probs_map["distilbert_finetuned"] + (1 - w_bert) * probs_map[best_linear_name]
            name = f"ensemble_{best_linear_name}_distilbert_{int(w_bert*100)}"
            m = _metrics(y_val, p.argmax(axis=1))
            ens_candidates.append((name, p, m, {"distilbert_finetuned": w_bert, best_linear_name: round(1 - w_bert, 2)}))
    elif best_linear_name in probs_map and "pytorch_tfidf_mlp" in probs_map:
        p = 0.5 * probs_map["pytorch_tfidf_mlp"] + 0.5 * probs_map[best_linear_name]
        name = f"ensemble_{best_linear_name}_mlp_50"
        m = _metrics(y_val, p.argmax(axis=1))
        ens_candidates.append((name, p, m, {"pytorch_tfidf_mlp": 0.5, best_linear_name: 0.5}))

    best_ens = None
    if ens_candidates:
        best_ens = max(ens_candidates, key=lambda x: x[2]["macro_f1"])
        ename, eprobs, em, eweights = best_ens
        probs_map[ename] = eprobs
        rows.append({
            "model": ename,
            "val_macro_f1": em["macro_f1"],
            "val_weighted_f1": em["weighted_f1"],
            "val_accuracy": em["accuracy"],
            "val_precision": em["macro_precision"],
            "val_recall": em["macro_recall"],
            "cv_5fold_macro_f1": None,
        })

    comp_df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    comp_df.to_csv(met_dir / "model_comparison.csv", index=False)

    print("\n=== Model Comparison (Shared 80/20 Stratified Validation Split) ===")
    print(comp_df.to_string(index=False))

    # Pick winner
    winner_name = comp_df.iloc[0]["model"]
    winner_probs = probs_map[winner_name]
    winner_preds = winner_probs.argmax(axis=1)

    # Classification report
    report_str = classification_report(y_val, winner_preds, target_names=classes, digits=4)
    (met_dir / "classification_report_best.txt").write_text(
        f"Best Model: {winner_name}\n\n{report_str}\n", encoding="utf-8"
    )
    print(f"\n=== Best Model Classification Report: {winner_name} ===\n{report_str}")

    # Plot: Model comparison bar chart
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    plot_df = comp_df.sort_values("val_macro_f1", ascending=True)
    colors = ["#2ca02c" if m == winner_name else "#4c72b0" for m in plot_df["model"]]
    bars = ax.barh(plot_df["model"], plot_df["val_macro_f1"], color=colors)
    ax.set_title("Validation Macro F1 Comparison Across Approaches")
    ax.set_xlabel("Macro F1 Score")
    ax.set_xlim(max(0.0, plot_df["val_macro_f1"].min() - 0.05), min(1.0, plot_df["val_macro_f1"].max() + 0.04))
    for bar, v in zip(bars, plot_df["val_macro_f1"]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot: Confusion Matrix (raw & row-normalized)
    cm = confusion_matrix(y_val, winner_preds)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_title(f"Confusion Matrix (Counts) - {winner_name}")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (Row-Normalized) - {winner_name}")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # Error analysis
    val_raw = df["property_address"].astype(str).values[va_idx]
    val_true_lbl = [classes[i] for i in y_val]
    val_pred_lbl = [classes[i] for i in winner_preds]
    max_conf = winner_probs.max(axis=1)

    err_df = pd.DataFrame({
        "row_idx": va_idx,
        "true_label": val_true_lbl,
        "pred_label": val_pred_lbl,
        "confidence": np.round(max_conf, 4),
        "clean_address": [normalize_address(x) for x in val_raw],
        "raw_address": val_raw,
    })
    mis_df = err_df[err_df["true_label"] != err_df["pred_label"]].sort_values("confidence", ascending=False)
    mis_df.to_csv(met_dir / "error_analysis.csv", index=False)

    pair_counts = (
        mis_df.groupby(["true_label", "pred_label"]).size().sort_values(ascending=False).head(10)
    )
    err_lines = [
        f"Best Model: {winner_name}",
        f"Validation Samples: {len(y_val)} | Misclassified: {len(mis_df)} ({len(mis_df)/len(y_val)*100:.2f}%)",
        "",
        "Top Confusion Pairs (True -> Predicted):",
    ]
    for (t, p), c in pair_counts.items():
        err_lines.append(f"  {t:16s} -> {p:16s}: {c}")
    err_lines.append("\nTop 10 Highest-Confidence Errors:")
    for _, r in mis_df.head(10).iterrows():
        err_lines.append(
            f"  [{r['true_label']} -> {r['pred_label']} | conf={r['confidence']:.3f}] {r['clean_address'][:140]}"
        )
    (met_dir / "error_analysis_summary.txt").write_text("\n".join(err_lines) + "\n", encoding="utf-8")

    # Save winner metadata for predict.py
    if winner_name.startswith("ensemble_") and best_ens is not None:
        metadata = {
            "winner_name": winner_name,
            "model_type": "ensemble",
            "classes": classes,
            "weights": best_ens[3],
            "val_metrics": best_ens[2],
            "best_linear_name": best_linear_name,
        }
    elif winner_name == "distilbert_finetuned":
        metadata = {
            "winner_name": winner_name,
            "model_type": "distilbert",
            "classes": classes,
            "val_metrics": _metrics(y_val, winner_preds),
            "max_length": nn_res.get("distilbert_finetuned", {}).get("max_length", 160),
        }
    else:
        metadata = {
            "winner_name": winner_name,
            "model_type": "classical",
            "classes": classes,
            "val_metrics": _metrics(y_val, winner_preds),
            "classical_key": winner_name,
        }

    (best_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved best_model/metadata.json -> winner: {winner_name} ({metadata['model_type']})")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None)
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    run_evaluation(args.input, args.output_dir)

