"""Text cleaning + tokenisation. The web demo (web/app.js) re-implements EXACTLY this logic."""
import re

_NON_ALNUM = re.compile(r"[^a-z0-9'\s]")


def clean(text) -> str:
    t = str(text).lower().replace("\u2019", "'").replace("\u2018", "'")
    t = _NON_ALNUM.sub(" ", t)            # punctuation -> space (apostrophes kept: "don't")
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text) -> list:
    c = clean(text)
    return c.split() if c else []


def encode(tokens, stoi, max_len):
    """Truncate to max_len (keep first tokens); unknown -> 1 (<unk>); never return empty."""
    ids = [stoi.get(w, 1) for w in tokens[:max_len]]
    return ids or [1]
