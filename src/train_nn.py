"""GPU Neural Network experiments (PyTorch MLP on TF-IDF + Fine-tuned DistilBERT).

Logs per-epoch Training Accuracy, Validation Accuracy, Training Loss, and Validation Loss,
and saves learning curve plots for overfitting/underfitting diagnostics.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.preprocessing import DomainFeatureExtractor, normalize_address, resolve_dataset_path

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def plot_learning_curves(history: dict, title: str, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_acc"], marker="o", label="Training Accuracy")
    axes[0].plot(epochs, history["val_acc"], marker="s", label="Validation Accuracy")
    axes[0].set_title(f"{title} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_loss"], marker="o", label="Training Loss")
    axes[1].plot(epochs, history["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title(f"{title} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class ResidualTextMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(
    raw_train, y_train, raw_val, y_val, classes, device, out_dir: Path, best_dir: Path, epochs: int = 18
) -> tuple[dict, np.ndarray]:
    set_seed(SEED)
    print(f"\n=== Training PyTorch MLP on {device} ===")
    t0 = time.perf_counter()

    tr_clean = [normalize_address(x) for x in raw_train]
    va_clean = [normalize_address(x) for x in raw_val]

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=12000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=12000, sublinear_tf=True)
    dom_ext = DomainFeatureExtractor()
    scaler = StandardScaler()

    X_tr = hstack([w_vec.fit_transform(tr_clean), c_vec.fit_transform(tr_clean)], format="csr").toarray().astype(np.float32)
    X_va = hstack([w_vec.transform(va_clean), c_vec.transform(va_clean)], format="csr").toarray().astype(np.float32)
    Xd_tr = scaler.fit_transform(dom_ext.fit_transform(raw_train)).astype(np.float32) * 0.25
    Xd_va = scaler.transform(dom_ext.transform(raw_val)).astype(np.float32) * 0.25

    X_tr = np.hstack([X_tr, Xd_tr])
    X_va = np.hstack([X_va, Xd_va])

    # Inverse-frequency class weights
    counts = np.bincount(y_train, minlength=len(classes)).astype(np.float32)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.tensor(y_train, dtype=torch.long))
    va_ds = TensorDataset(torch.from_numpy(X_va), torch.tensor(y_val, dtype=torch.long))
    tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    model = ResidualTextMLP(X_tr.shape[1], len(classes), hidden_dim=256, dropout=0.5).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_probs = None
    best_state = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * len(yb)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_total += len(yb)
        scheduler.step()

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        probs_list = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += loss.item() * len(yb)
                probs = torch.softmax(logits, dim=1)
                probs_list.append(probs.cpu().numpy())
                va_correct += (logits.argmax(dim=1) == yb).sum().item()
                va_total += len(yb)

        probs_all = np.vstack(probs_list).astype(np.float32)
        tr_loss = tr_loss_sum / tr_total
        va_loss = va_loss_sum / va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total
        va_f1 = f1_score(y_val, probs_all.argmax(axis=1), average="macro")

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(va_loss))
        history["train_acc"].append(float(tr_acc))
        history["val_acc"].append(float(va_acc))
        history["val_macro_f1"].append(float(va_f1))

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_probs = probs_all
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_epoch = ep

        if ep in (1, 3, 5, 8, 12, 15, epochs):
            print(
                f"  Epoch {ep:02d}/{epochs} | Train Acc: {tr_acc:.4f} | Val Acc: {va_acc:.4f} | "
                f"Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Macro F1: {va_f1:.4f}"
            )

    plot_learning_curves(history, "PyTorch TF-IDF MLP", out_dir / "figures" / "nn_mlp_learning_curves.png")
    torch.save(best_state, best_dir / "mlp_state.pt")

    metrics = _metrics(y_val, best_probs.argmax(axis=1))
    metrics.update({
        "best_epoch": int(best_epoch),
        "epochs_total": int(epochs),
        "train_val_time_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    })
    print(f"[VAL] pytorch_tfidf_mlp   | Best Epoch {best_epoch} | Macro F1: {metrics['macro_f1']:.4f} | Acc: {metrics['accuracy']:.4f}")
    return metrics, best_probs


class AddressDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=160):
        self.enc = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item


def train_distilbert(
    raw_train,
    y_train,
    raw_val,
    y_val,
    classes,
    device,
    out_dir: Path,
    best_dir: Path,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 5,
    batch_size: int = 32,
    max_length: int = 160,
) -> tuple[dict, np.ndarray]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    set_seed(SEED)
    print(f"\n=== Fine-tuning {model_name} on {device} ===")
    t0 = time.perf_counter()

    tr_clean = [normalize_address(x) for x in raw_train]
    va_clean = [normalize_address(x) for x in raw_val]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(classes)
    ).to(device)

    tr_ds = AddressDataset(tr_clean, y_train, tokenizer, max_length=max_length)
    va_ds = AddressDataset(va_clean, y_val, tokenizer, max_length=max_length)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, pin_memory=(device.type == "cuda"))

    counts = np.bincount(y_train, minlength=len(classes)).astype(np.float32)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_probs = None
    best_epoch = 0
    save_dir = best_dir / "distilbert"
    save_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for batch in tr_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(out.logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tr_loss_sum += loss.item() * len(labels)
            tr_correct += (out.logits.argmax(dim=1) == labels).sum().item()
            tr_total += len(labels)

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        probs_list = []
        with torch.no_grad():
            for batch in va_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(out.logits, labels)
                va_loss_sum += loss.item() * len(labels)
                probs = torch.softmax(out.logits.float(), dim=1)
                probs_list.append(probs.cpu().numpy())
                va_correct += (out.logits.argmax(dim=1) == labels).sum().item()
                va_total += len(labels)

        probs_all = np.vstack(probs_list).astype(np.float32)
        tr_loss = tr_loss_sum / tr_total
        va_loss = va_loss_sum / va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total
        va_f1 = f1_score(y_val, probs_all.argmax(axis=1), average="macro")

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(va_loss))
        history["train_acc"].append(float(tr_acc))
        history["val_acc"].append(float(va_acc))
        history["val_macro_f1"].append(float(va_f1))

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_probs = probs_all
            best_epoch = ep
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

        print(
            f"  Epoch {ep}/{epochs} | Train Acc: {tr_acc:.4f} | Val Acc: {va_acc:.4f} | "
            f"Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Macro F1: {va_f1:.4f}"
        )

    plot_learning_curves(history, "DistilBERT Fine-Tuning", out_dir / "figures" / "distilbert_learning_curves.png")
    metrics = _metrics(y_val, best_probs.argmax(axis=1))
    metrics.update({
        "best_epoch": int(best_epoch),
        "epochs_total": int(epochs),
        "model_name": model_name,
        "max_length": int(max_length),
        "train_val_time_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    })
    print(f"[VAL] distilbert_finetuned| Best Epoch {best_epoch} | Macro F1: {metrics['macro_f1']:.4f} | Acc: {metrics['accuracy']:.4f}")
    return metrics, best_probs


def run_nn(input_path: str | None = None, output_dir: str = "reports", skip_transformer: bool = False) -> dict:
    data_path = resolve_dataset_path(input_path)
    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    met_dir = out_dir / "metrics"
    cache_dir = out_dir / "cache"
    best_dir = Path("best_model")
    for d in (fig_dir, met_dir, cache_dir, best_dir):
        d.mkdir(parents=True, exist_ok=True)

    split = np.load(cache_dir / "split_indices.npz", allow_pickle=True)
    tr_idx = split["train_idx"]
    va_idx = split["val_idx"]
    classes = split["classes"].tolist()
    label_to_id = {c: i for i, c in enumerate(classes)}

    df = pd.read_csv(data_path)
    raw_texts = df["property_address"].astype(str).values
    y = np.array([label_to_id[c] for c in df["categories"].astype(str).values], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    results = {}
    val_probs = {"y_val": y[va_idx]}

    mlp_metrics, mlp_probs = train_mlp(
        raw_texts[tr_idx], y[tr_idx], raw_texts[va_idx], y[va_idx], classes, device, out_dir, best_dir
    )
    results["pytorch_tfidf_mlp"] = mlp_metrics
    val_probs["pytorch_tfidf_mlp"] = mlp_probs

    if not skip_transformer:
        try:
            bert_metrics, bert_probs = train_distilbert(
                raw_texts[tr_idx], y[tr_idx], raw_texts[va_idx], y[va_idx], classes, device, out_dir, best_dir
            )
            results["distilbert_finetuned"] = bert_metrics
            val_probs["distilbert_finetuned"] = bert_probs
        except Exception as e:
            print(f"WARNING: DistilBERT fine-tuning skipped due to error: {e}")
            results["distilbert_error"] = str(e)

    np.savez(cache_dir / "nn_val_probs.npz", **val_probs)
    (met_dir / "nn_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--skip-transformer", action="store_true")
    args = parser.parse_args()
    run_nn(args.input, args.output_dir, args.skip_transformer)

