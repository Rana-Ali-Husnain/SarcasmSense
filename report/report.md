# SarcasmSense: Basic RNN vs. LSTM for Sarcastic Headline Detection
*Name, course, instructor, date*

## 1. Dataset and preprocessing
- **Source / size:** Kaggle News Headlines Dataset for Sarcasm Detection (v2), `[N]` rows; after cleaning `[N']` (`outputs/data_stats.json`).
- **Cleaning:** lowercase, punctuation removed, `[n]` empties and `[n]` duplicates removed. State why `article_link` was excluded (label leakage).
- **Split:** stratified 70/15/15, seed 42 → `[train/val/test]` rows, sarcastic ratio `[~0.44]` in each. Same CSVs for both models.
- **Class balance:** roughly balanced, so accuracy is meaningful; F1 reported for completeness. *(insert `data_overview.png`)*
- **Sequence length:** mean `[x]` tokens, 95th pct `[x]`, max `[x]`; truncated at `[max_len]` (covers 99%), per-batch padding + packing. Long-tail headlines are the main length challenge.
- **Vocabulary:** top 8,000 training tokens; val/test OOV rate `[x]%` (from `data_stats.json`), a limitation for rare names/words.

## 2. Models and training
| | Basic RNN | LSTM |
|---|---|---|
| Layers | Embedding(64) → `nn.RNN`(128, tanh) → Dropout(0.3) → Linear(1) | Embedding(64) → `nn.LSTM`(128) → Dropout(0.3) → Linear(1) |
| Parameters | `[x]` | `[x]` |
| Shared | Adam 1e-3, batch 64, BCE-with-logits, clip 1.0, seed 42, early stopping on val loss |

Challenges to discuss with evidence from your curves: vanishing gradients and short memory in the RNN (slower/noisier convergence, `[observation]`), over-fitting of the from-scratch embedding (train/val gap after epoch `[k]`), and why packing + clipping were needed.

## 3. Results (held-out test set, `[N]` headlines)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Basic RNN | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| LSTM | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

*(insert `training_curves.png`, `confusion_matrices.png`, `accuracy_by_length.png`)*

**Qualitative analysis.** Pick 2–3 rows per category from `outputs/error_analysis.md` (both correct / LSTM only / RNN only / both wrong). For each: the headline, both probabilities, and why. Check whether the length-bucket plot supports the "LSTM handles longer context better" hypothesis, and say honestly if it does not.

## 4. Limitations
Single run/seed (no variance estimate, so small gaps may be noise); source-style confound (Onion vs. HuffPost writing style may be learned instead of irony); no pre-trained knowledge, so world-knowledge irony is out of reach; 8k vocabulary and unidirectional models; headlines only, with no context; labels come from the publication, not human irony judgments.
**Future work:** several seeds, bidirectional/GRU, attention, pre-trained embeddings as a separate study.
