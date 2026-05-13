
import torch
import torch.nn as nn
import torch.nn as nn

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True, bidirectional=True)
        self.dropout   = nn.Dropout(0.5)
        self.fc        = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        embedded    = self.dropout(self.embedding(x))
        _, (h_n, _) = self.lstm(embedded)
    # Bidirectional: h_n có shape (2, batch, hidden)
    # Cần concat forward + backward
        h = torch.cat((h_n[-2], h_n[-1]), dim=1)  # → (batch, hidden*2)
        return self.fc(self.dropout(h))