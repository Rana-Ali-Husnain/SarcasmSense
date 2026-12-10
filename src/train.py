"""Phase 3a: train Basic RNN and LSTM with IDENTICAL data, seed, hyper-parameters; keep best-val-loss weights."""
import json, random, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from config import *
from dataset import HeadlineDS, collate, load_split, load_vocab
from models import SarcasmClassifier, count_params

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run_epoch(model, loader, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    tot = cor = n = 0
    with torch.set_grad_enabled(train):
        for X, L, y in loader:
            X, y = X.to(dev), y.to(dev)
            logits = model(X, L)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step()
            tot += loss.item() * len(y); cor += ((logits > 0).float() == y).sum().item(); n += len(y)
    return tot / n, cor / n


def main():
    WEIGHTS.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    itos, stoi, max_len = load_vocab(WEIGHTS / "vocab.json")
    ds = {k: HeadlineDS(load_split(k), stoi, max_len) for k in ["train", "val"]}
    val_loader = DataLoader(ds["val"], batch_size=256, collate_fn=collate)
    loss_fn = nn.BCEWithLogitsLoss()
    config = dict(vocab_size=len(itos), emb_dim=EMB_DIM, hidden_dim=HIDDEN, dropout=DROPOUT, max_len=max_len,
                  batch_size=BATCH, lr=LR, epochs=EPOCHS, patience=PATIENCE, clip=CLIP, seed=SEED, models={})
    history = {}
    for name in ["rnn", "lstm"]:
        set_seed(SEED)                                            # same init RNG + same batch order for both
        g = torch.Generator().manual_seed(SEED)
        loader = DataLoader(ds["train"], batch_size=BATCH, shuffle=True, collate_fn=collate, generator=g)
        model = SarcasmClassifier(len(itos), EMB_DIM, HIDDEN, name, DROPOUT).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        h = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[]); best, best_ep, bad = 1e9, 0, 0
        print(f"\n=== {name.upper()} | params={count_params(model):,} | device={dev} ===")
        for ep in range(1, EPOCHS + 1):
            t0 = time.time()
            trl, tra = run_epoch(model, loader, loss_fn, opt)
            vl, va = run_epoch(model, val_loader, loss_fn)
            for k, v in zip(h, [trl, tra, vl, va]): h[k].append(v)
            print(f"ep {ep:02d} | train {trl:.4f}/{tra:.4f} | val {vl:.4f}/{va:.4f} | {time.time()-t0:.1f}s")
            if vl < best:
                best, best_ep, bad = vl, ep, 0
                torch.save(model.state_dict(), WEIGHTS / f"{name}_best.pt")
            else:
                bad += 1
                if bad >= PATIENCE:
                    print("early stop"); break
        history[name] = h
        config["models"][name] = dict(params=count_params(model), best_epoch=best_ep, best_val_loss=best)
    json.dump(config, open(WEIGHTS / "model_config.json", "w"), indent=2)
    json.dump(history, open(OUT / "history.json", "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, c in [("rnn", "#e45756"), ("lstm", "#4c78a8")]:
        e = range(1, len(history[name]["val_loss"]) + 1)
        ax[0].plot(e, history[name]["train_loss"], c=c, ls="--", label=f"{name.upper()} train")
        ax[0].plot(e, history[name]["val_loss"], c=c, label=f"{name.upper()} val")
        ax[1].plot(e, history[name]["train_acc"], c=c, ls="--", label=f"{name.upper()} train")
        ax[1].plot(e, history[name]["val_acc"], c=c, label=f"{name.upper()} val")
    ax[0].set_title("Loss (BCE)"); ax[1].set_title("Accuracy")
    for a in ax: a.set_xlabel("epoch"); a.legend(); a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=150)


if __name__ == "__main__":
    main()
