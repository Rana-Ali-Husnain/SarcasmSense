"""Single source of truth for paths and hyper-parameters (identical for RNN and LSTM)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_JSON = Path(os.environ.get("RAW_JSON", ROOT / "data/raw/Sarcasm_Headlines_Dataset_v2.json"))
SPLIT_DIR = ROOT / "data/splits"
WEIGHTS = ROOT / "weights"
OUT = ROOT / "outputs"
WEB_DATA = ROOT / "web/model_data"

SEED = 42                 # one seed for split, init and batch order
MAX_VOCAB = 8000          # incl. <pad>=0 and <unk>=1 ; built on TRAIN only
EMB_DIM = 64
HIDDEN = 128
DROPOUT = 0.3
BATCH = 64
LR = 1e-3
EPOCHS = int(os.environ.get("EPOCHS", 15))
PATIENCE = 4              # early stopping on validation loss
CLIP = 1.0                # gradient clipping (helps the vanilla RNN)
PAD, UNK = "<pad>", "<unk>"
