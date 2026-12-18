"""Exploratory Data Analysis & Unicode noise audit for the property address dataset."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.preprocessing import HOMOGLYPH_MAP, normalize_address, resolve_dataset_path


def run_eda(input_path: str | None = None, output_dir: str = "reports") -> dict:
    data_path = resolve_dataset_path(input_path)
    out = Path(output_dir)
    fig_dir = out / "figures"
    met_dir = out / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df["clean_address"] = df["property_address"].apply(normalize_address)

    # Non-ASCII audit before cleaning
    non_ascii_before = Counter()
    unicode_cat_counts = Counter()
    for s in df["property_address"].dropna():
        for ch in s:
            if ord(ch) > 127:
                non_ascii_before[ch] += 1
                unicode_cat_counts[unicodedata.category(ch)] += 1

    # Non-ASCII audit after cleaning
    non_ascii_after = Counter()
    for s in df["clean_address"].dropna():
        for ch in s:
            if ord(ch) > 127:
                non_ascii_after[ch] += 1

    noise_buckets = {
        "Cyrillic/Greek homoglyphs": sum(
            cnt for ch, cnt in non_ascii_before.items() if ch in HOMOGLYPH_MAP
        ),
        "Zero-width / format chars (Cf)": sum(
            cnt for ch, cnt in non_ascii_before.items() if unicodedata.category(ch) == "Cf"
        ),
        "Fullwidth digits (0-9)": sum(
            cnt for ch, cnt in non_ascii_before.items() if 0xFF10 <= ord(ch) <= 0xFF19
        ),
        "Replacement char (U+FFFD)": non_ascii_before.get("\ufffd", 0),
        "Smart quotes & dashes": sum(
            cnt for ch, cnt in non_ascii_before.items() if ch in "\u2013\u2014\u2018\u2019\u201c\u201d"
        ),
    }

    summary = {
        "dataset_path": data_path,
        "num_rows": int(len(df)),
        "columns": df.columns.tolist()[:2],
        "null_counts": {k: int(v) for k, v in df[["property_address", "categories"]].isnull().sum().items()},
        "exact_duplicates": int(df[["property_address", "categories"]].duplicated().sum()),
        "duplicate_raw_addresses": int(df["property_address"].duplicated().sum()),
        "duplicate_clean_addresses": int(df["clean_address"].duplicated().sum()),
        "class_distribution": {k: int(v) for k, v in df["categories"].value_counts().items()},
        "class_percentages": {
            k: round(float(v), 2)
            for k, v in (df["categories"].value_counts(normalize=True) * 100).items()
        },
        "raw_length_quantiles": {
            str(q): float(v)
            for q, v in df["property_address"].str.len().quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).items()
        },
        "clean_length_quantiles": {
            str(q): float(v)
            for q, v in df["clean_address"].str.len().quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).items()
        },
        "unique_non_ascii_before": int(len(non_ascii_before)),
        "total_non_ascii_before": int(sum(non_ascii_before.values())),
        "unique_non_ascii_after": int(len(non_ascii_after)),
        "total_non_ascii_after": int(sum(non_ascii_after.values())),
        "unicode_categories_before": dict(unicode_cat_counts),
        "noise_buckets": noise_buckets,
    }

    (met_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot 1: Class distribution
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = df["categories"].value_counts().index
    counts = df["categories"].value_counts().values
    bars = ax.bar(order, counts, color=sns.color_palette("viridis", len(order)))
    ax.set_title("Property Address Class Distribution (n = {:,})".format(len(df)))
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    for bar, c in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 45,
            f"{c:,}\n({c/len(df)*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(counts) * 1.18)
    plt.tight_layout()
    fig.savefig(fig_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Unicode noise breakdown
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    labels = list(noise_buckets.keys())
    vals = list(noise_buckets.values())
    bars = ax.barh(labels[::-1], vals[::-1], color=sns.color_palette("mako", len(labels)))
    ax.set_title("Raw-Text Non-ASCII / Unicode Noise Breakdown (Before Normalization)")
    ax.set_xlabel("Character Occurrence Count")
    for bar, v in zip(bars, vals[::-1]):
        ax.text(bar.get_width() + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18)
    plt.tight_layout()
    fig.savefig(fig_dir / "unicode_noise_summary.png", dpi=150)
    plt.close(fig)

    print(f"EDA complete. Saved reports to {out.resolve()}")
    print(
        f"Non-ASCII chars before cleaning: {summary['total_non_ascii_before']:,} "
        f"({summary['unique_non_ascii_before']} unique) -> "
        f"after cleaning: {summary['total_non_ascii_after']:,} "
        f"({summary['unique_non_ascii_after']} unique)"
    )
    print(f"Duplicate raw addresses: {summary['duplicate_raw_addresses']} | clean duplicates: {summary['duplicate_clean_addresses']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Path to training CSV")
    parser.add_argument("--output-dir", default="reports", help="Directory for EDA outputs")
    args = parser.parse_args()
    run_eda(args.input, args.output_dir)

