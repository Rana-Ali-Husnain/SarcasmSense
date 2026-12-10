# SarcasmSense: Detecting Verbal Irony in Headlines Using Basic RNN vs. LSTM

Binary sequence classification (`is_sarcastic`: 1 = sarcastic, 0 = genuine) comparing a **Basic RNN (`nn.RNN`)** and an **LSTM (`nn.LSTM`)**, both with an embedding layer trained from scratch (no GloVe/BERT), on a **single dataset** and **one deterministic split**.

**Live demo:** `[Vercel URL]` | **Video:** `[YouTube URL]` | **Report:** `report/report.md`

## Dataset (single source)
Rishabh Misra, *News Headlines Dataset For Sarcasm Detection*, Kaggle:
https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection
Sarcastic headlines come from TheOnion, genuine ones from HuffPost. File used: `Sarcasm_Headlines_Dataset_v2.json` (JSON-Lines, ~28.6k rows; the v1 file also works).

## Setup
```bash
git clone <your-repo-url> && cd SarcasmSense
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# get the data (either option) and put the JSON at data/raw/
pip install kaggle && kaggle datasets download -d rmisra/news-headlines-dataset-for-sarcasm-detection -p data/raw --unzip
```
Google Colab: upload the repo, `!pip install -q -r requirements.txt`, upload the JSON to `data/raw/`, then run the commands below with `!` (a GPU is optional; CPU trains in a few minutes).

## Data preparation (exactly what `src/prepare_data.py` does)
1. Read the JSON-Lines file; keep only `headline` and `is_sarcastic`. **`article_link` is deliberately ignored**: its domain (theonion.com / huffingtonpost.com) leaks the label.
2. Clean: lowercase, curly apostrophes to `'`, every character outside `a-z 0-9 ' whitespace` becomes a space, collapse whitespace.
3. Drop empty strings after cleaning, drop headlines duplicated with *conflicting* labels, drop remaining exact duplicates.
4. Stratified split **70/15/15, `random_state=42`**, saved to `data/splits/{train,val,test}.csv` and reused by both models.
5. Whitespace tokenisation; vocabulary = 8,000 most frequent **training** tokens + `<pad>`(0) + `<unk>`(1). Val/test words outside it map to `<unk>`.
6. Truncate to `max_len` = 99th percentile of training lengths (stored in `weights/vocab.json`); pad per batch and pack with true lengths so the final hidden state is the last real word.

## Reproduce
```bash
cd src
python prepare_data.py     # splits, vocab, outputs/data_stats.json, data_overview.png
python train.py            # weights/rnn_best.pt, weights/lstm_best.pt, outputs/training_curves.png
python evaluate.py         # outputs/metrics.json, confusion_matrices.png, error_analysis.md, test_predictions.csv
python export_web.py       # web/model_data/* for the demo
# or everything:  ./run_all.sh
```
Both models share: embedding 64, hidden 128, dropout 0.3, Adam lr 1e-3, batch 64, 15 epochs max, early stopping (patience 4) on validation loss, gradient clipping 1.0, seed 42. The best-validation-loss checkpoint is the one evaluated, once, on the test set.

## Demo (Vercel)
Static site, no serverless functions: both models run in the browser in plain JS using weights exported to `web/model_data/`.
```bash
cd web && python -m http.server 8000     # local preview at http://localhost:8000
npx vercel --prod                        # deploy from /web (or import the repo and set Root Directory = web, no build command)
```
Commit `web/model_data/` (about 4 MB) and `weights/*.pt` so the demo and checkpoints are in the public repo.

## Layout
```
data/{raw,splits}  src/  weights/  outputs/  web/  report/  README.md  requirements.txt
```
