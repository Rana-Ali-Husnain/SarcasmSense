"""Phase 3b: evaluate both best checkpoints on the SAME held-out test set + qualitative error analysis."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from config import *
from dataset import HeadlineDS, collate, load_split, load_vocab
from models import SarcasmClassifier
from text import tokenize


@torch.no_grad()
def predict(name, cfg, stoi, df):
    m = SarcasmClassifier(cfg["vocab_size"], cfg["emb_dim"], cfg["hidden_dim"], name, cfg["dropout"])
    m.load_state_dict(torch.load(WEIGHTS / f"{name}_best.pt", map_location="cpu")); m.eval()
    probs = []
    for X, L, _ in DataLoader(HeadlineDS(df, stoi, cfg["max_len"]), batch_size=256, collate_fn=collate):
        probs.append(torch.sigmoid(m(X, L)))
    return torch.cat(probs).numpy()


def why(cat, r, median_len):
    notes = []
    if r.n_unk >= 2: notes.append(f"{r.n_unk} out-of-vocabulary tokens hide possible cues")
    if r.n_tok >= 1.5 * median_len: notes.append("long headline: the RNN's final state is dominated by the last few words")
    if r.n_tok <= 6: notes.append("very short headline: little context to exploit")
    base = {"both_correct": "strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing)",
            "lstm_only": "gated memory carried earlier context to the end; the RNN's state drifted",
            "rnn_only": "LSTM missed it - likely over-fitting to a misleading word; a useful counter-example",
            "both_wrong": "irony needs world knowledge or is label-noisy; neither model has more than surface cues"}[cat]
    return "; ".join([base] + notes)


def main():
    cfg = json.load(open(WEIGHTS / "model_config.json")); _, stoi, _ = load_vocab(WEIGHTS / "vocab.json")
    test = load_split("test"); y = test["is_sarcastic"].values
    P = {n: predict(n, cfg, stoi, test) for n in ["rnn", "lstm"]}
    metrics = {"test_size": int(len(test))}
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, n in zip(ax, ["rnn", "lstm"]):
        pred = (P[n] >= 0.5).astype(int)
        metrics[n] = dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred), recall=recall_score(y, pred),
                          f1=f1_score(y, pred), **cfg["models"][n])
        cm = confusion_matrix(y, pred); a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="black")
        a.set_xticks([0, 1], ["Genuine", "Sarcastic"]); a.set_yticks([0, 1], ["Genuine", "Sarcastic"])
        a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(f"{n.upper()} (acc {metrics[n]['accuracy']:.3f})")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrices.png", dpi=150)

    df = pd.DataFrame({"headline": test["headline_raw"], "label": y, "p_rnn": P["rnn"], "p_lstm": P["lstm"]})
    df["rnn_ok"] = ((df.p_rnn >= .5).astype(int) == df.label); df["lstm_ok"] = ((df.p_lstm >= .5).astype(int) == df.label)
    toks = [tokenize(t) for t in test["headline"]]
    df["n_tok"] = [len(t) for t in toks]; df["n_unk"] = [sum(w not in stoi for w in t) for t in toks]
    df.to_csv(OUT / "test_predictions.csv", index=False)

    # accuracy by length bucket -> evidence for the "longer context" hypothesis
    bins = [0, 8, 12, 16, 10_000]; labels = ["<=8", "9-12", "13-16", ">16"]
    df["bucket"] = pd.cut(df.n_tok, bins=bins, labels=labels)
    b = df.groupby("bucket", observed=True).agg(n=("label", "size"), rnn_acc=("rnn_ok", "mean"), lstm_acc=("lstm_ok", "mean"))
    metrics["by_length"] = b.round(4).reset_index().astype({"bucket": str}).to_dict("records")
    ax2 = b[["rnn_acc", "lstm_acc"]].plot.bar(figsize=(6, 3.5), color=["#e45756", "#4c78a8"], rot=0)
    ax2.set_ylim(.5, 1); ax2.set_title("Test accuracy by headline length (tokens)"); plt.tight_layout()
    plt.savefig(OUT / "accuracy_by_length.png", dpi=150)

    # ---- error analysis: 8 examples per category, deterministic -------------------------
    med = float(df.n_tok.median()); N = 8
    cats = {"both_correct": df[df.rnn_ok & df.lstm_ok].assign(s=lambda d: -(d.p_rnn - .5).abs() - (d.p_lstm - .5).abs()),
            "lstm_only": df[~df.rnn_ok & df.lstm_ok].assign(s=lambda d: -(d.p_lstm - d.p_rnn).abs()),
            "rnn_only": df[df.rnn_ok & ~df.lstm_ok].assign(s=lambda d: -(d.p_lstm - d.p_rnn).abs()),
            "both_wrong": df[~df.rnn_ok & ~df.lstm_ok].assign(s=lambda d: -(d.p_rnn - .5).abs() - (d.p_lstm - .5).abs())}
    rows, md = [], ["# Qualitative error analysis (held-out test set)\n"]
    for c, d in cats.items():
        metrics[f"n_{c}"] = int(len(d)); md.append(f"\n## {c} ({len(d)} test headlines)\n")
        md.append("| headline | true | RNN p | LSTM p | note |\n|---|---|---|---|---|")
        for r in d.sort_values("s").head(N).itertuples():
            note = why(c, r, med)
            rows.append(dict(category=c, headline=r.headline, label=int(r.label), p_rnn=round(float(r.p_rnn), 4),
                             p_lstm=round(float(r.p_lstm), 4), note=note))
            md.append(f"| {r.headline} | {'sarcastic' if r.label else 'genuine'} | {r.p_rnn:.2f} | {r.p_lstm:.2f} | {note} |")
    open(OUT / "error_analysis.md", "w", encoding="utf-8").write("\n".join(md))
    json.dump(rows, open(OUT / "web_examples.json", "w"), indent=1)
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2, default=float)
    print(pd.DataFrame({n: {k: round(metrics[n][k], 4) for k in ["accuracy", "precision", "recall", "f1"]} for n in ["rnn", "lstm"]}))
    print(b.round(3))


if __name__ == "__main__":
    main()
