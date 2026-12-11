"""numpy-only inference for the two trained models (no PyTorch needed on Streamlit Cloud)."""
import json, re
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "web" / "model_data"


def tokenize(t):  # identical to src/text.py
    c = str(t).lower().replace("\u2019", "'").replace("\u2018", "'")
    c = re.sub(r"[^a-z0-9'\s]", " ", c)
    c = re.sub(r"\s+", " ", c).strip()
    return c.split() if c else []


def load():
    man = json.load(open(DATA / "manifest.json"))
    vocab = json.load(open(DATA / "vocab.json"))
    stoi = {w: i for i, w in enumerate(vocab["itos"])}
    models = {}
    for name, m in man["models"].items():
        buf = np.fromfile(DATA / m["file"], dtype="<f4")
        models[name] = {k: buf[t["offset"]: t["offset"] + int(np.prod(t["shape"]))].reshape(t["shape"])
                        for k, t in m["tensors"].items()}
    return models, stoi, vocab["max_len"]


def encode(text, stoi, max_len):
    ids = [stoi.get(w, 1) for w in tokenize(text)[:max_len]]
    return ids or [1]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _head(p, h):
    return float(_sig(p["fc.weight"][0] @ h + p["fc.bias"][0]))


def run_rnn(p, ids):
    h = np.zeros(p["rnn.weight_hh_l0"].shape[0], dtype=np.float32)
    for i in ids:
        h = np.tanh(p["rnn.weight_ih_l0"] @ p["emb.weight"][i] + p["rnn.bias_ih_l0"]
                    + p["rnn.weight_hh_l0"] @ h + p["rnn.bias_hh_l0"])
    return _head(p, h)


def run_lstm(p, ids):
    H = p["rnn.weight_hh_l0"].shape[1]
    h = np.zeros(H, dtype=np.float32); c = np.zeros(H, dtype=np.float32)
    for i in ids:
        g = (p["rnn.weight_ih_l0"] @ p["emb.weight"][i] + p["rnn.bias_ih_l0"]
             + p["rnn.weight_hh_l0"] @ h + p["rnn.bias_hh_l0"])
        ig, fg, gg, og = _sig(g[:H]), _sig(g[H:2 * H]), np.tanh(g[2 * H:3 * H]), _sig(g[3 * H:])
        c = fg * c + ig * gg
        h = og * np.tanh(c)
    return _head(p, h)


def predict(text, models, stoi, max_len):
    ids = encode(text, stoi, max_len)
    return {"rnn": run_rnn(models["rnn"], ids), "lstm": run_lstm(models["lstm"], ids)}
