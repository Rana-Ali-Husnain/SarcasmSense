"""Phase 4a: export weights as raw float32 + manifest so the browser runs both models (no server, no ONNX needed)."""
import json, shutil
import numpy as np, torch
from config import *


def main():
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(WEIGHTS / "model_config.json"))
    manifest = {"emb_dim": cfg["emb_dim"], "hidden_dim": cfg["hidden_dim"], "max_len": cfg["max_len"], "models": {}}
    for name in ["rnn", "lstm"]:
        sd = torch.load(WEIGHTS / f"{name}_best.pt", map_location="cpu")
        chunks, layout, off = [], {}, 0
        for k, v in sd.items():
            a = v.numpy().astype("<f4").ravel(); layout[k] = {"shape": list(v.shape), "offset": off}
            chunks.append(a); off += a.size
        np.concatenate(chunks).tofile(WEB_DATA / f"{name}.bin")
        manifest["models"][name] = {"file": f"{name}.bin", "tensors": layout}
    json.dump(manifest, open(WEB_DATA / "manifest.json", "w"))
    shutil.copy(WEIGHTS / "vocab.json", WEB_DATA / "vocab.json")
    for f in ["metrics.json", "history.json", "web_examples.json", "training_curves.png",
              "confusion_matrices.png", "accuracy_by_length.png"]:
        shutil.copy(OUT / f, WEB_DATA / f)
    print("exported ->", WEB_DATA)


if __name__ == "__main__":
    main()
