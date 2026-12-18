"""Classical ML & LightGBM 5-fold Stratified CV experiments with shared 80/20 val split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.preprocessing import DomainFeatureExtractor, normalize_address, resolve_dataset_path

SEED = 42
N_FOLDS = 5


def build_features(train_raw, val_raw):
    """Fit vectorizers and domain scaler ONLY on train_raw; transform both."""
    train_clean = [normalize_address(x) for x in train_raw]
    val_clean = [normalize_address(x) for x in val_raw]

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=45000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=65000,
        sublinear_tf=True,
    )
    dom_ext = DomainFeatureExtractor()
    dom_scaler = StandardScaler()

    Xw_tr = word_vec.fit_transform(train_clean)
    Xw_va = word_vec.transform(val_clean)

    Xc_tr = char_vec.fit_transform(train_clean)
    Xc_va = char_vec.transform(val_clean)

    Xd_tr_raw = dom_ext.fit_transform(train_raw)
    Xd_va_raw = dom_ext.transform(val_raw)
    Xd_tr = csr_matrix(dom_scaler.fit_transform(Xd_tr_raw) * 0.25)
    Xd_va = csr_matrix(dom_scaler.transform(Xd_va_raw) * 0.25)

    X_tr = hstack([Xw_tr, Xc_tr, Xd_tr], format="csr")
    X_va = hstack([Xw_va, Xc_va, Xd_va], format="csr")

    # Compact representation for LightGBM (SVD on text TF-IDF + raw domain features)
    X_text_tr = hstack([Xw_tr, Xc_tr], format="csr")
    X_text_va = hstack([Xw_va, Xc_va], format="csr")

    artefacts = {
        "word_vec": word_vec,
        "char_vec": char_vec,
        "dom_ext": dom_ext,
        "dom_scaler": dom_scaler,
    }
    return X_tr, X_va, X_text_tr, X_text_va, Xd_tr_raw, Xd_va_raw, artefacts


def _metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def make_models(seed: int = SEED) -> dict:
    return {
        "tfidf_logreg": LogisticRegression(
            C=3.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
        "tfidf_linear_svc": CalibratedClassifierCV(
            LinearSVC(C=0.6, class_weight="balanced", random_state=seed),
            cv=3,
            method="sigmoid",
        ),
        "tfidf_sgd_log": SGDClassifier(
            loss="log_loss",
            alpha=1.5e-5,
            penalty="l2",
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
    }


def run_classical(input_path: str | None = None, output_dir: str = "reports") -> dict:
    data_path = resolve_dataset_path(input_path)
    out = Path(output_dir)
    cache_dir = out / "cache"
    met_dir = out / "metrics"
    cache_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)
    best_dir = Path("best_model")
    best_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    raw_texts = df["property_address"].astype(str).values
    le = LabelEncoder()
    y = le.fit_transform(df["categories"].astype(str).values)
    classes = le.classes_.tolist()
    n_classes = len(classes)

    # Shared stratified 80/20 split (also used by Neural Network & Transformer)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_split_idx, va_split_idx = next(sss.split(raw_texts, y))
    np.savez(
        cache_dir / "split_indices.npz",
        train_idx=tr_split_idx,
        val_idx=va_split_idx,
        classes=np.array(classes, dtype=object),
    )

    # --- 1) 5-fold Stratified Cross-Validation ---
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    model_names = list(make_models().keys()) + ["lgbm_svd_domain"]
    oof_probs = {name: np.zeros((len(y), n_classes), dtype=np.float32) for name in model_names}
    fold_times = {name: 0.0 for name in model_names}

    print(f"Running {N_FOLDS}-fold Stratified CV on {len(df):,} rows ({n_classes} classes)...")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(raw_texts, y), start=1):
        X_tr, X_va, Xt_tr, Xt_va, Xd_tr, Xd_va, _ = build_features(raw_texts[tr_idx], raw_texts[va_idx])
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Linear models
        for name, clf in make_models(SEED + fold).items():
            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)
            oof_probs[name][va_idx] = probs.astype(np.float32)
            fold_times[name] += time.perf_counter() - t0

        # LightGBM on SVD(256) + domain features (zero leakage inside fold)
        t0 = time.perf_counter()
        svd = TruncatedSVD(n_components=192, random_state=SEED + fold)
        Xsvd_tr = svd.fit_transform(Xt_tr).astype(np.float32)
        Xsvd_va = svd.transform(Xt_va).astype(np.float32)
        Xlgb_tr = np.hstack([Xsvd_tr, Xd_tr])
        Xlgb_va = np.hstack([Xsvd_va, Xd_va])

        lgbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            class_weight="balanced",
            n_estimators=700,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=SEED + fold,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(
            Xlgb_tr,
            y_tr,
            eval_set=[(Xlgb_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_probs["lgbm_svd_domain"][va_idx] = lgbm.predict_proba(Xlgb_va).astype(np.float32)
        fold_times["lgbm_svd_domain"] += time.perf_counter() - t0
        print(f"  Completed fold {fold}/{N_FOLDS}")

    cv_results = {}
    for name in model_names:
        preds = oof_probs[name].argmax(axis=1)
        m = _metrics(y, preds)
        m["cv_time_sec"] = round(fold_times[name], 2)
        cv_results[name] = m
        print(
            f"[CV] {name:20s} | Macro F1: {m['macro_f1']:.4f} | "
            f"Acc: {m['accuracy']:.4f} | Time: {m['cv_time_sec']:.1f}s"
        )

    # --- 2) Shared 80/20 Validation Split Evaluation (apples-to-apples with NN / Transformer) ---
    print("\nTraining on shared 80/20 split for exact comparison & artefact export...")
    X_tr, X_va, Xt_tr, Xt_va, Xd_tr, Xd_va, val_artefacts = build_features(
        raw_texts[tr_split_idx], raw_texts[va_split_idx]
    )
    y_tr, y_va = y[tr_split_idx], y[va_split_idx]

    val_probs = {}
    val_results = {}
    fitted_linear = {}
    for name, clf in make_models(SEED).items():
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_va).astype(np.float32)
        dt = time.perf_counter() - t0
        val_probs[name] = probs
        m = _metrics(y_va, probs.argmax(axis=1))
        m["train_val_time_sec"] = round(dt, 2)
        val_results[name] = m
        fitted_linear[name] = clf
        print(f"[VAL] {name:19s} | Macro F1: {m['macro_f1']:.4f} | Acc: {m['accuracy']:.4f}")

    # LightGBM on shared 80/20 split
    t0 = time.perf_counter()
    svd_val = TruncatedSVD(n_components=192, random_state=SEED)
    Xlgb_tr = np.hstack([svd_val.fit_transform(Xt_tr).astype(np.float32), Xd_tr])
    Xlgb_va = np.hstack([svd_val.transform(Xt_va).astype(np.float32), Xd_va])
    lgbm_val = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        class_weight="balanced",
        n_estimators=700,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_val.fit(
        Xlgb_tr,
        y_tr,
        eval_set=[(Xlgb_va, y_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    probs_lgbm = lgbm_val.predict_proba(Xlgb_va).astype(np.float32)
    val_probs["lgbm_svd_domain"] = probs_lgbm
    m_lgbm = _metrics(y_va, probs_lgbm.argmax(axis=1))
    m_lgbm["train_val_time_sec"] = round(time.perf_counter() - t0, 2)
    val_results["lgbm_svd_domain"] = m_lgbm
    print(f"[VAL] {'lgbm_svd_domain':19s} | Macro F1: {m_lgbm['macro_f1']:.4f} | Acc: {m_lgbm['accuracy']:.4f}")

    # Save probabilities & results
    np.savez(cache_dir / "classical_oof_probs.npz", y=y, **{k: v for k, v in oof_probs.items()})
    np.savez(cache_dir / "classical_val_probs.npz", y_val=y_va, **{k: v for k, v in val_probs.items()})
    summary = {
        "classes": classes,
        "cv_5fold": cv_results,
        "val_80_20": val_results,
    }
    (met_dir / "classical_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Fit & save full-data classical bundle (vectorizers + linear models) for inference/ensemble
    print("\nFitting full-data classical bundle for deployment candidates...")
    full_clean = [normalize_address(x) for x in raw_texts]
    word_vec_full = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=45000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )
    char_vec_full = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=65000, sublinear_tf=True
    )
    dom_ext_full = DomainFeatureExtractor()
    dom_scaler_full = StandardScaler()

    Xw_full = word_vec_full.fit_transform(full_clean)
    Xc_full = char_vec_full.fit_transform(full_clean)
    Xd_full_raw = dom_ext_full.fit_transform(raw_texts)
    Xd_full = csr_matrix(dom_scaler_full.fit_transform(Xd_full_raw) * 0.25)
    X_full = hstack([Xw_full, Xc_full, Xd_full], format="csr")

    best_linear_name = max(
        ["tfidf_logreg", "tfidf_linear_svc", "tfidf_sgd_log"],
        key=lambda n: cv_results[n]["macro_f1"],
    )
    full_models = {}
    for name, clf in make_models(SEED).items():
        clf.fit(X_full, y)
        full_models[name] = clf

    joblib.dump(
        {
            "label_encoder": le,
            "word_vec": word_vec_full,
            "char_vec": char_vec_full,
            "dom_ext": dom_ext_full,
            "dom_scaler": dom_scaler_full,
            "models": full_models,
            "best_linear_name": best_linear_name,
        },
        best_dir / "classical_bundle.joblib",
    )

    print(f"Best linear model by 5-fold CV Macro F1: {best_linear_name} ({cv_results[best_linear_name]['macro_f1']:.4f})")
    print(f"Saved classical bundle to {(best_dir / 'classical_bundle.joblib').resolve()}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Path to training CSV")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    run_classical(args.input, args.output_dir)

