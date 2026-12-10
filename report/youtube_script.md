# YouTube narration script (about 4:30)

**Slide 1: Title and problem (0:00–0:40)**
"Hi, I'm [Name]. This project, SarcasmSense, asks: can a neural network tell when a news headline is sarcastic? Media monitors and sentiment tools often read satire like 'Area Man Thrilled To Spend Entire Sunday Assembling Flat-Pack Furniture' as genuinely positive news. I compare two sequence models, a basic RNN and an LSTM, both built and trained from scratch."

**Slide 2: Data (0:40–1:25)**
"I used one dataset, the Kaggle News Headlines Dataset for Sarcasm Detection: Onion headlines are sarcastic, HuffPost headlines are genuine. I lowercased, stripped punctuation, removed duplicates and empty rows, and deliberately ignored the article link because its domain gives away the label. One stratified 70/15/15 split with seed 42 was saved to CSV and reused by both models. The vocabulary is built on training data only, to avoid leakage, capped at 8,000 words, and headlines are padded or truncated to [max_len] tokens."

**Slide 3: Models (1:25–2:15)**
"Both models share the same pipeline: a 64-dimensional embedding learned from scratch, a 128-unit recurrent layer, dropout, and a single output neuron. The only difference is the recurrent cell. The basic RNN squeezes everything into one tanh state and suffers from vanishing gradients; the LSTM adds input, forget and output gates plus a cell state so it can keep earlier words. Same optimizer, learning rate, batch size and seed, so the comparison is fair."

**Slide 4: Results (2:15–3:30)**
"On the held-out test set of [N] headlines, the RNN reached [acc] accuracy and [F1] F1, while the LSTM reached [acc] and [F1]. Here are the training curves: [describe convergence and overfitting]. The confusion matrices show [describe which errors dominate]. Splitting by headline length, [state whether the LSTM's advantage grows on longer headlines]."

**Slide 5: Error analysis (3:30–4:05)**
"Here are real test examples. Where both models succeed, headlines use clearly Onion-style phrasing. [Example] is one the LSTM got right and the RNN missed, probably because the cue appears early in the sentence. And here are cases where both fail: the irony needs world knowledge that a model trained from scratch on 28 thousand headlines simply doesn't have."

**Slide 6: Demo, limits, wrap-up (4:05–4:35)**
"Everything runs in the browser on Vercel: type a headline and see both models side by side. Limitations: one seed, a possible source-style confound, and no pre-trained knowledge. Thanks for watching; code and demo links are in the description."
