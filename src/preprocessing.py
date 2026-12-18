"""Raw-text Unicode normalization and domain feature extraction for noisy property addresses.

Handles real-world noise observed in the dataset:
1. Mid-word zero-width / invisible format characters (U+200B, U+200C, U+200D, etc.)
2. Fullwidth digits and punctuation (folded via Unicode NFKC)
3. Cross-script Cyrillic and Greek homoglyphs (explicit confusable mapping table)
4. Smart quotes and typographic dashes
5. Encoding replacement characters (U+FFFD, often in runs replacing multi-byte punctuation)
6. Irregular whitespace and punctuation spacing
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Explicit cross-script confusable mapping for homoglyphs that NFKC does NOT fold.
HOMOGLYPH_MAP = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0432": "b",  # в
    "\u0441": "c",  # с
    "\u0435": "e",  # е
    "\u0455": "s",  # ѕ
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u043a": "k",  # к
    "\u043c": "m",  # м
    "\u043d": "h",  # н
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0442": "t",  # т
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0421": "C",  # С
    "\u0415": "E",  # Е
    "\u0405": "S",  # Ѕ
    "\u0406": "I",  # І
    "\u0408": "J",  # Ј
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0422": "T",  # Т
    "\u0423": "Y",  # У
    "\u0425": "X",  # Х
    # Greek uppercase
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
    # Greek lowercase
    "\u03b1": "a",  # α
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bd": "v",  # ν
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
}

HOMOGLYPH_TRANS = str.maketrans(HOMOGLYPH_MAP)

PUNCTUATION_MAP = {
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2015": "-",
    "\u2212": "-",  # minus
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": ",",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u00a0": " ",  # non-breaking space
    "\u202f": " ",
    "\u2007": " ",
}
PUNCTUATION_TRANS = str.maketrans(PUNCTUATION_MAP)

ZERO_WIDTH_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]"
)
FFFD_RE = re.compile(r"\ufffd+")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTISPACE_RE = re.compile(r"\s+")
# Insert space between a multi-digit number and a letter word of 3+ chars (e.g., "3Village" -> "3 Village")
# while keeping short codes like "2bhk", "1st", "2nd", "3rd", "4th", "nh4" intact.
DIGIT_TO_WORD_RE = re.compile(r"(\d)([a-z]{4,})\b")
# Normalize common Indian address punctuation spacing
PUNCT_SPACE_RE = re.compile(r"\s*([,;:|])\s*")


def normalize_address(text: object, lowercase: bool = True) -> str:
    """Clean a single raw property address string deterministically.

    Order matters:
    1. Strip invisible/zero-width format chars directly so mid-word splits rejoin.
    2. Normalize typographic punctuation and non-breaking spaces.
    3. Fold NFKC (converts fullwidth digits ０-９ -> 0-9, ligatures, etc.).
    4. Map Cyrillic/Greek homoglyphs to ASCII Latin equivalents.
    5. Replace U+FFFD runs with a space separator (prevents token fusion).
    6. Strip control chars, normalize whitespace, and lightly clean boundaries.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        # Handle NaN/float safely
        if isinstance(text, float) and np.isnan(text):
            return ""
        text = str(text)

    # 1. Strip zero-width & format characters (rejoins split words)
    s = ZERO_WIDTH_RE.sub("", text)

    # Remove any remaining Unicode 'Cf' format characters
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")

    # 2. Replace encoding replacement chars (often 3-byte punctuation lost) with space
    s = FFFD_RE.sub(" ", s)

    # 3. Typographic punctuation -> ASCII
    s = s.translate(PUNCTUATION_TRANS)

    # 4. Unicode NFKC folds fullwidth digits/letters & compatibility forms
    s = unicodedata.normalize("NFKC", s)

    # 5. Cross-script homoglyphs -> Latin ASCII
    s = s.translate(HOMOGLYPH_TRANS)

    # 6. Drop stray control chars
    s = CTRL_RE.sub(" ", s)

    if lowercase:
        s = s.lower()

    # Standardize separator spacing slightly
    s = PUNCT_SPACE_RE.sub(r" \1 ", s)
    s = MULTISPACE_RE.sub(" ", s).strip()

    # Separate fused digit+long-word boundaries (e.g., "88/3village" -> "88/3 village")
    if lowercase:
        s = DIGIT_TO_WORD_RE.sub(r"\1 \2", s)

    return s


def compute_noise_stats(text: object) -> Tuple[int, int, int, int, int, float]:
    """Return (raw_len, zero_width_cnt, homoglyph_cnt, fullwidth_cnt, fffd_cnt, non_ascii_ratio)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return (0, 0, 0, 0, 0, 0.0)
    s = str(text)
    raw_len = len(s)
    if raw_len == 0:
        return (0, 0, 0, 0, 0, 0.0)
    zw = len(ZERO_WIDTH_RE.findall(s))
    hg = sum(1 for ch in s if ch in HOMOGLYPH_MAP)
    fw = sum(1 for ch in s if 0xFF10 <= ord(ch) <= 0xFF19 or 0xFF01 <= ord(ch) <= 0xFF5E)
    ff = s.count("\ufffd")
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return (raw_len, zw, hg, fw, ff, non_ascii / raw_len)


def _compile_patterns(terms: Iterable[str]) -> re.Pattern:
    escaped = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


DOMAIN_PATTERNS = {
    "flat": _compile_patterns([
        "flat", "flt", "apartment", "apt", "floor", "flr", "tower", "wing",
        "bhk", "residency", "residence", "chs", "co-op", "housing society",
        "penthouse", "studio", "duplex", "condo", "block", "enclave", "heights",
        "palace", "regency", "elite", "vista", "crest", "greens", "towers",
        "building", "bldg", "phase", "society", "annex", "annexe",
    ]),
    "commercial": _compile_patterns([
        "shop", "office", "off", "showroom", "commercial", "comm", "mall",
        "plaza", "arcade", "godown", "warehouse", "industrial", "ind", "gala",
        "bazaar", "market", "complex", "retail", "clinic", "hospital", "hotel",
        "restaurant", "cafe", "cabin", "kiosk", "chamber", "center", "centre",
        "business", "corporate", "factory", "unit", "store", "booth", "sco",
        "scf", "booth", "shed", "plinth", "basement",
    ]),
    "land": _compile_patterns([
        "land", "parcel", "survey", "sy", "khasra", "khata", "khatian", "gat",
        "gata", "mouza", "mouje", "agricultural", "agri", "farm", "acre",
        "acres", "hectare", "hectares", "hissa", "taluka", "tal", "tehsil",
        "pargana", "village", "vill", "gram", "revenue", "khet", "bigha",
        "guntha", "decimal", "decimals", "are", "non-agriculture", "na land",
        "plot area", "s no", "sno", "rs no", "ts no", "gut",
    ]),
    "houseplot": _compile_patterns([
        "house", "h.no", "h no", "hno", "plot", "plt", "villa", "bungalow",
        "banglow", "row house", "makan", "kothi", "independent", "tenement",
        "niwas", "bhawan", "bhavan", "sadan", "open plot", "residential plot",
        "corner plot", "malmatta", "milkat", "d.no", "dno", "door no", "ward",
        "gali", "street", "road", "nagar", "colony", "mohalla", "basti",
        "cottage", "mansion", "homestead", "layout", "chawl",
    ]),
    "others": _compile_patterns([
        "na", "nana", "nil", "none", "null", "unknown", "test", "sample",
        "parking", "garage", "terrace", "basement", "common", "passage",
        "corridor", "lobby", "staircase", "lift", "garden", "open space",
        "road widening", "reservation",
    ]),
}

PINCODE_RE = re.compile(r"\b[1-9]\d{5}\b")
AREA_UNIT_RE = re.compile(
    r"\b(?:sq\.?\s*(?:ft|fts|feet|mt|mtr|mtrs|meter|meters|yd|yds|yard|yards)|"
    r"sft|sqm|sqyd|acre|acres|hectare|hectares|decimal|decimals|guntha|bigha|gaj)\b",
    re.IGNORECASE,
)
SLASH_NUM_RE = re.compile(r"\d+\s*/\s*\d+")
FLOOR_NUM_RE = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)\s*floor|floor[\s:-]*\d{1,2}|ground\s*floor|gf|ff|sf|tf)\b",
    re.IGNORECASE,
)
LEADING_FLAT_RE = re.compile(r"^\s*(?:flat|flt|apt|apartment|unit)\b", re.IGNORECASE)
LEADING_SHOP_RE = re.compile(r"^\s*(?:shop|office|showroom|gala|commercial|sco|scf)\b", re.IGNORECASE)
LEADING_PLOT_RE = re.compile(r"^\s*(?:plot|house|h\.?\s*no|makan|villa|bungalow|open\s+plot)\b", re.IGNORECASE)
LEADING_LAND_RE = re.compile(r"^\s*(?:survey|gat|gata|khasra|khata|land|mouza|sy\.?\s*no)\b", re.IGNORECASE)
NANA_RUN_RE = re.compile(r"(?:\bna\b[\s,/-]*){2,}", re.IGNORECASE)


def get_domain_feature_names() -> List[str]:
    names = [
        "raw_len",
        "zw_count",
        "homoglyph_count",
        "fullwidth_count",
        "fffd_count",
        "non_ascii_ratio",
        "clean_len",
        "word_count",
        "avg_word_len",
        "digit_count",
        "digit_ratio",
        "comma_count",
        "slash_count",
        "hyphen_count",
        "has_pincode",
        "area_unit_count",
        "slash_num_count",
        "floor_mention_count",
        "is_short_lt30",
        "is_long_gt250",
        "leading_flat",
        "leading_shop",
        "leading_plot",
        "leading_land",
        "nana_run_count",
    ]
    for key in DOMAIN_PATTERNS:
        names.append(f"kw_count_{key}")
        names.append(f"kw_present_{key}")
    # Compact ratio comparisons
    for key in DOMAIN_PATTERNS:
        names.append(f"kw_share_{key}")
    # Relative clean checks
    names.extend(["has_sqft_word", "has_sqmt_word", "has_survey_word", "has_flat_word", "has_shop_office_word"])
    return names


class AddressTextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer returning cleaned lowercase address strings."""

    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> List[str]:
        return [normalize_address(x, lowercase=self.lowercase) for x in X]


class DomainFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract deterministic structural, domain keyword, and raw-noise numeric features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        rows = []
        for raw in X:
            raw_len, zw, hg, fw, ff, non_ascii_ratio = compute_noise_stats(raw)
            clean = normalize_address(raw, lowercase=True)
            clean_len = len(clean)
            tokens = clean.split()
            word_count = len(tokens)
            avg_word_len = (sum(len(t) for t in tokens) / word_count) if word_count else 0.0
            digit_count = sum(ch.isdigit() for ch in clean)
            digit_ratio = (digit_count / clean_len) if clean_len else 0.0
            comma_count = clean.count(",")
            slash_count = clean.count("/")
            hyphen_count = clean.count("-")
            has_pincode = 1.0 if PINCODE_RE.search(clean) else 0.0
            area_unit_count = float(len(AREA_UNIT_RE.findall(clean)))
            slash_num_count = float(len(SLASH_NUM_RE.findall(clean)))
            floor_mention_count = float(len(FLOOR_NUM_RE.findall(clean)))
            is_short_lt30 = 1.0 if clean_len < 30 else 0.0
            is_long_gt250 = 1.0 if clean_len > 250 else 0.0
            leading_flat = 1.0 if LEADING_FLAT_RE.search(clean) else 0.0
            leading_shop = 1.0 if LEADING_SHOP_RE.search(clean) else 0.0
            leading_plot = 1.0 if LEADING_PLOT_RE.search(clean) else 0.0
            leading_land = 1.0 if LEADING_LAND_RE.search(clean) else 0.0
            nana_run_count = float(len(NANA_RUN_RE.findall(clean)))

            kw_counts = {k: float(len(p.findall(clean))) for k, p in DOMAIN_PATTERNS.items()}
            total_kw = sum(kw_counts.values())

            feat = [
                float(raw_len),
                float(zw),
                float(hg),
                float(fw),
                float(ff),
                float(non_ascii_ratio),
                float(clean_len),
                float(word_count),
                float(avg_word_len),
                float(digit_count),
                float(digit_ratio),
                float(comma_count),
                float(slash_count),
                float(hyphen_count),
                has_pincode,
                area_unit_count,
                slash_num_count,
                floor_mention_count,
                is_short_lt30,
                is_long_gt250,
                leading_flat,
                leading_shop,
                leading_plot,
                leading_land,
                nana_run_count,
            ]
            for k in DOMAIN_PATTERNS:
                c = kw_counts[k]
                feat.append(c)
                feat.append(1.0 if c > 0 else 0.0)
            for k in DOMAIN_PATTERNS:
                feat.append(kw_counts[k] / total_kw if total_kw > 0 else 0.0)
            feat.extend([
                1.0 if ("sq.ft" in clean or "sq ft" in clean or "sqft" in clean) else 0.0,
                1.0 if ("sq.mt" in clean or "sq mt" in clean or "sqmt" in clean) else 0.0,
                1.0 if ("survey" in clean or "khasra" in clean or "khata" in clean or "gat no" in clean) else 0.0,
                1.0 if "flat" in clean else 0.0,
                1.0 if ("shop" in clean or "office" in clean) else 0.0,
            ])
            rows.append(feat)
        return np.asarray(rows, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(get_domain_feature_names(), dtype=object)


def resolve_dataset_path(explicit_path: Optional[str] = None) -> str:
    """Resolve the training CSV path, supporting both canonical and exported filenames."""
    from pathlib import Path

    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {p}")
        return str(p)

    candidates = [
        Path("train_dataset.csv"),
        Path("train_dataset - train_dataset.csv.csv"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        "Could not find training CSV. Expected 'train_dataset.csv' or "
        "'train_dataset - train_dataset.csv.csv', or pass --input <path>."
    )

