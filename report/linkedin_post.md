Can a neural network get the joke? 🤔

I just finished **SarcasmSense**, a deep learning project that detects sarcasm in news headlines and compares a **Basic RNN** with an **LSTM**, both trained from scratch in PyTorch.

📰 Why it matters: media monitors and sentiment tools often read satire as literal news.

🔬 What I did
• One dataset (Kaggle news headlines), a single fixed 70/15/15 split, train-only vocabulary to avoid leakage
• Identical embeddings, hidden size, optimizer and seed for a fair RNN vs. LSTM comparison
• Evaluated on a held-out test set with accuracy, precision, recall, F1, confusion matrices and error analysis

📊 Results: LSTM [XX.X]% accuracy / [XX.X] F1 vs. Basic RNN [XX.X]% / [XX.X] F1. [One-sentence takeaway.]

🌐 Try the live demo and compare both models side by side (runs entirely in your browser): [Vercel link]
💻 Code: [GitHub link]
🎥 Walkthrough: [YouTube link]

[Project image: training curves or demo screenshot]

Thank you [Instructor Tag] for the guidance!

#DeepLearning #NLP #PyTorch #LSTM #MachineLearning #SarcasmDetection
