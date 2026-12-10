import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class SarcasmClassifier(nn.Module):
    """Embedding (trained from scratch) -> nn.RNN | nn.LSTM -> dropout -> Linear(1).
    The ONLY difference between the two models is `rnn_type`."""

    def __init__(self, vocab_size, emb_dim, hidden_dim, rnn_type="lstm", dropout=0.3):
        super().__init__()
        self.rnn_type = rnn_type
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        cell = nn.LSTM if rnn_type == "lstm" else nn.RNN   # nn.RNN = tanh Elman RNN
        self.rnn = cell(emb_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        # packing makes the model read only real tokens, so the last hidden state is the last WORD
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.rnn_type == "lstm":
            h = h[0]                      # (h_n, c_n) -> h_n
        return self.fc(self.drop(h[-1])).squeeze(1)   # raw logit; sigmoid(logit) = P(sarcastic)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
