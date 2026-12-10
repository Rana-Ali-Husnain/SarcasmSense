import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from text import tokenize, encode
from config import SPLIT_DIR


def load_vocab(path):
    v = json.load(open(path, encoding="utf-8"))
    return v["itos"], {w: i for i, w in enumerate(v["itos"])}, v["max_len"]


def load_split(name):
    return pd.read_csv(SPLIT_DIR / f"{name}.csv", keep_default_na=False)


class HeadlineDS(Dataset):
    def __init__(self, df, stoi, max_len):
        self.y = df["is_sarcastic"].values.astype("float32")
        self.x = [encode(tokenize(t), stoi, max_len) for t in df["headline"]]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    """Right-pad to the longest sequence in the batch; return true lengths for packing."""
    lens = torch.tensor([len(x) for x, _ in batch])
    X = torch.zeros(len(batch), int(lens.max()), dtype=torch.long)
    for i, (x, _) in enumerate(batch):
        X[i, : len(x)] = torch.tensor(x)
    y = torch.tensor([float(y) for _, y in batch])
    return X, lens, y
