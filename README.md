# SarcasmSense: Detecting Verbal Irony in Headlines Using Basic RNN vs. LSTM

Binary sequence classification (`is_sarcastic`: 1 = sarcastic, 0 = genuine) comparing a **Basic RNN (`nn.RNN`)** and an **LSTM (`nn.LSTM`)**, both with an embedding layer trained from scratch (no GloVe/BERT), on a **single dataset** and **one deterministic split**.

**Author:** Rana Ali Husnain (SU92-BSCSM-F23-122), Deep Learning

| | |
|---|---|
| Live demo | https://sarcasmsense.streamlit.app |
| Video (presentation) | https://youtu.be/LNJfwhfRZpg |
| LinkedIn post | https://lnkd.in/p/dRWUNF_J |
| Slides | [Google Drive](https://docs.google.com/presentation/d/1S01yVJiopRbJ1vkt-pavm2qCaPk4MQ4y/edit?usp=sharing&ouid=109821129166928634241&rtpof=true&sd=true) |
| Report | `report/` |

## Results (held-out test set, 4,276 headlines)
| Model | Accuracy | Precision | Recall | F1 | Parameters |
|---|---|---|---|---|---|
| Basic RNN | 0.8515 | 0.8263 | 0.8706 | 0.8479 | 536,961 |
| LSTM | 0.8449 | 0.8287 | 0.8495 | 0.8390 | 611,457 |

The two models perform about equally. The 0.65-point accuracy gap (220 headlines only the RNN got right vs. 192 only the LSTM) is not statistically significant (McNemar p ≈ 0.17). Headlines average about 10 tokens, so long-range memory is rarely the bottleneck. The RNN was at least as accurate as the LSTM in every length bucket. See `outputs/` for curves, confusion matrices and `error_analysis.md`.

## Dataset (single source)
Rishabh Misra, *News Headlines Dataset For Sarcasm Detection*, Kaggle:
https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection
Sarcastic headlines come from TheOnion, genuine ones from HuffPost. File used: `Sarcasm_Headlines_Dataset_v2.json` (JSON-Lines, 28,619 rows).

## Setup
```bash
git clone https://github.com/Rana-Ali-Husnain/SarcasmSense && cd SarcasmSense
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download the dataset and put the JSON at data/raw/
pip install kaggle && kaggle datasets download -d rmisra/news-headlines-dataset-for-sarcasm-detection -p data/raw --unzip
```
Google Colab: upload the repo, `!pip install -q -r requirements.txt`, upload the JSON to `data/raw/`, then run the commands below with `!`. CPU is enough.

## Data preparation (what `src/prepare_data.py` does)
1. Read the JSON-Lines file; keep only `headline` and `is_sarcastic`. **`article_link` is ignored** because its domain leaks the label.
2. Clean: lowercase, curly apostrophes to `'`, characters outside `a-z 0-9 ' whitespace` become spaces, collapse whitespace.
3. Drop empty rows, headlines duplicated with conflicting labels, and exact duplicates (116 removed, 28,503 rows kept).
4. Stratified split **70/15/15, `random_state=42`** saved to `data/splits/{train,val,test}.csv` (19,952 / 4,275 / 4,276) and reused by both models.
5. Whitespace tokenisation; vocabulary = 8,000 most frequent **training** tokens + `<pad>` and `<unk>`.
6. Truncate to 19 tokens (99th percentile of training lengths); pad per batch and pack with true lengths.

## Reproduce
```bash
cd src
python prepare_data.py     # splits, vocab, outputs/data_stats.json
python train.py            # weights/rnn_best.pt, weights/lstm_best.pt, outputs/training_curves.png
python evaluate.py         # metrics.json, confusion_matrices.png, error_analysis.md, test_predictions.csv
python export_web.py       # web/model_data/* used by the demo
# or everything: ./run_all.sh
```
Shared settings: embedding 64, hidden 128, dropout 0.3, Adam lr 1e-3, batch 64, up to 15 epochs, early stopping (patience 4) on validation loss, gradient clipping 1.0, seed 42. The best-validation-loss checkpoint is evaluated once on the test set.

## Demo (Streamlit)
The live demo is deployed on Streamlit Community Cloud: https://sarcasmsense.streamlit.app
It runs both trained models with NumPy (no PyTorch needed) from the exported weights in `web/model_data/`.
```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py        # local preview at http://localhost:8501
```
To deploy: Streamlit Community Cloud → Create app → this repo, branch `main`, main file `streamlit_app/app.py`.
`web/` also contains a static HTML/JavaScript version of the demo (browser-side inference) that can be hosted on any static host.

## Layout
```
data/{raw,splits}  src/  weights/  outputs/  streamlit_app/  web/  report/  README.md  requirements.txt
```
