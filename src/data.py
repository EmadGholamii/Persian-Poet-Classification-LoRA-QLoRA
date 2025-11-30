"""Local Ganjoor split loading, Persian normalization, and leakage-aware preparation."""
from pathlib import Path
import re
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILES = {"train": "Train.csv", "val": "Val.csv", "test": "Test.csv"}
REQUIRED_COLUMNS = ("text", "cat", "poet")


def normalize_persian(text):
    """The normalization used in the original notebooks."""
    return text.strip().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")


def text_key(text):
    """A normalized exact-text key used for leakage checks, not model input."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", normalize_persian(text))).strip()


def read_raw(directory=ROOT / "data" / "raw"):
    frames = {}
    for split, filename in SPLIT_FILES.items():
        path = Path(directory) / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; see data/README.md.")
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{filename}: missing columns {sorted(missing)}")
        frames[split] = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    return frames


def prepare_splits(raw, policy="clean"):
    """Return prepared frames and sorted train-derived poet names.

    clean: keep the first exact normalized text, prioritizing train > val > test.
    historical: retain duplicates to reproduce the original split composition.
    Both policies remove missing/blank text and reject missing/unknown poets.
    Conflicting labels for identical normalized text are rejected in clean mode.
    """
    if policy not in ("clean", "historical"):
        raise ValueError("Split policy must be clean or historical.")
    frames = {}
    for name in SPLIT_FILES:
        df = raw[name].copy()
        if df["poet"].isna().any() or df["poet"].fillna("").str.strip().eq("").any():
            raise ValueError(f"{name}: missing poet label.")
        df = df.dropna(subset=["text"]).copy()
        df["text"] = df["text"].map(normalize_persian)
        df["_key"] = df["text"].map(text_key)
        frames[name] = df.loc[df["_key"].ne("")].reset_index(drop=True)
    labels = sorted(frames["train"]["poet"].unique().tolist())
    if not labels:
        raise ValueError("No training labels.")
    mapping = {name: index for index, name in enumerate(labels)}
    for split, df in frames.items():
        unknown = set(df["poet"]) - set(mapping)
        if unknown:
            raise ValueError(f"{split}: {len(unknown)} poet labels are absent from train.")
    if policy == "clean":
        all_pairs = pd.concat([df[["_key", "poet"]] for df in frames.values()], ignore_index=True)
        if (all_pairs.groupby("_key")["poet"].nunique() > 1).any():
            raise ValueError("Identical normalized text has conflicting poet labels; resolve before training.")
        seen = set()
        for split, df in frames.items():
            df = df.loc[~df["_key"].isin(seen)].drop_duplicates("_key", keep="first").copy()
            seen.update(df["_key"])
            frames[split] = df
    for split, df in frames.items():
        if df.empty:
            raise ValueError(f"{split}: no usable rows after preparation.")
        df["label"] = df["poet"].map(mapping).astype(int)
        frames[split] = df.drop(columns="_key").reset_index(drop=True)
    if set(frames["train"]["label"]) != set(mapping.values()):
        raise ValueError("A training class was removed.")
    return frames, labels


def load_splits(directory=ROOT / "data" / "raw", policy="clean"):
    return prepare_splits(read_raw(directory), policy)


def audit_dataset(raw):
    """Return aggregate split, overlap and class counts; no poem text is exported."""
    original, labels = prepare_splits(raw, "historical")
    clean, _ = prepare_splits(raw, "clean")
    key_frames = {s: df.assign(_key=df["text"].map(text_key)) for s, df in original.items()}
    split_rows, class_rows, overlap_rows = [], [], []
    for split, original_df in original.items():
        k = key_frames[split]["_key"]
        split_rows.append({
            "split": split, "raw_rows": len(raw[split]),
            "missing_text": int(raw[split]["text"].isna().sum()),
            "blank_text_after_normalization": len(raw[split]) - int(raw[split]["text"].isna().sum()) - len(original_df),
            "historical_rows": len(original_df), "duplicate_excess_rows": int(k.duplicated().sum()),
            "unique_texts": int(k.nunique()), "clean_rows": len(clean[split]),
            "classes": original_df["poet"].nunique(),
        })
        for lid, poet in enumerate(labels):
            class_rows.append({"split": split, "class_id": lid, "poet": poet,
                               "raw_count": int(raw[split]["poet"].eq(poet).sum()),
                               "historical_count": int(original_df["poet"].eq(poet).sum()),
                               "clean_count": int(clean[split]["poet"].eq(poet).sum())})
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        left, right = key_frames[first], key_frames[second]
        shared = set(left["_key"]) & set(right["_key"])
        a, b = left[left["_key"].isin(shared)], right[right["_key"].isin(shared)]
        inconsistent = (pd.concat([a, b]).groupby("_key")["poet"].nunique() > 1).sum()
        overlap_rows.append({"split_a": first, "split_b": second, "shared_unique_texts": len(shared),
                             "rows_in_a": len(a), "rows_in_b": len(b), "conflicting_labels": int(inconsistent)})
    return split_rows, overlap_rows, class_rows, labels
