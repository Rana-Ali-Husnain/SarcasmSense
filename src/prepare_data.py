"""Phase 2: load the single Kaggle JSON, clean, dedupe, split 70/15/15 (seed 42), build TRAIN-only vocab."""
import ast, json, math
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *
from text import clean, tokenize


def load_raw(path):
    """The file is JSON-Lines (one object per line). Fall back to literal_eval for the v1 file."""
    try:
        return pd.read_json(path, lines=True)
    except ValueError:
        return pd.DataFrame([ast.literal_eval(l) for l in open(path, encoding="utf-8") if l.strip()])


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)
    raw = load_raw(RAW_JSON)
    stats = {"raw_rows": len(raw), "columns": list(raw.columns)}
    df = raw[["headline", "is_sarcastic"]].rename(columns={"headline": "headline_raw"})  # article_link NOT used (it leaks the label)

    # --- cleaning -------------------------------------------------------------------
    df = df.dropna()
    df["headline"] = df["headline_raw"].map(clean)
    df = df[df["headline"].str.len() > 0]; stats["after_empty_removed"] = len(df)
    # a duplicated headline with CONFLICTING labels is ambiguous -> drop every copy
    conflict = df.groupby("headline")["is_sarcastic"].transform("nunique") > 1
    stats["conflicting_duplicates_dropped"] = int(conflict.sum()); df = df[~conflict]
    stats["exact_duplicates_dropped"] = int(df.duplicated("headline").sum())
    df = df.drop_duplicates("headline").reset_index(drop=True)
    df["is_sarcastic"] = df["is_sarcastic"].astype(int); stats["clean_rows"] = len(df)

    # --- one deterministic stratified 70/15/15 split ---------------------------------
    train, tmp = train_test_split(df, test_size=0.30, stratify=df["is_sarcastic"], random_state=SEED)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["is_sarcastic"], random_state=SEED)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.reset_index(drop=True).to_csv(SPLIT_DIR / f"{name}.csv", index=False)
        stats[f"{name}_size"] = len(part)
        stats[f"{name}_sarcastic_ratio"] = round(float(part["is_sarcastic"].mean()), 4)

    # --- vocabulary: TRAIN ONLY (no leakage) -----------------------------------------
    train_tokens = [tokenize(t) for t in train["headline"]]
    counts = Counter(w for toks in train_tokens for w in toks)
    itos = [PAD, UNK] + [w for w, _ in counts.most_common(MAX_VOCAB - 2)]
    lens = np.array([len(t) for t in train_tokens])
    max_len = int(math.ceil(np.percentile(lens, 99)))      # covers 99% of train headlines
    json.dump({"itos": itos, "max_len": max_len}, open(ROOT / "weights/vocab.json", "w"))
    known = set(itos)
    for name, part in [("val", val), ("test", test)]:
        toks = [w for t in part["headline"] for w in tokenize(t)]
        stats[f"{name}_oov_rate"] = round(sum(w not in known for w in toks) / max(len(toks), 1), 4)
    stats.update(vocab_size=len(itos), train_unique_words=len(counts), max_len=max_len,
                 train_len_mean=round(float(lens.mean()), 2), train_len_median=float(np.median(lens)),
                 train_len_p95=float(np.percentile(lens, 95)), train_len_max=int(lens.max()))
    json.dump(stats, open(OUT / "data_stats.json", "w"), indent=2)

    # --- figures ----------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].bar(["Genuine (0)", "Sarcastic (1)"], train["is_sarcastic"].value_counts().sort_index().values, color=["#4c78a8", "#e45756"])
    ax[0].set_title("Class balance (train)")
    ax[1].hist(lens, bins=range(0, int(lens.max()) + 2), color="#4c78a8")
    ax[1].axvline(max_len, color="red", ls="--", label=f"max_len={max_len}"); ax[1].legend()
    ax[1].set_title("Headline length (tokens, train)"); ax[1].set_xlim(0, 40)
    plt.tight_layout(); plt.savefig(OUT / "data_overview.png", dpi=150)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    (ROOT / "weights").mkdir(exist_ok=True)
    main()
