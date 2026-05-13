
import torch
import torch.nn as nn
import torch.nn as nn
import torch.nn.functional as F

# class SentimentLSTM(nn.Module):
#     def __init__(self, vocab_size, embed_dim, hidden_size, num_classes):
#         super().__init__()
#         self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
#         self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True, bidirectional=True)
#         self.dropout   = nn.Dropout(0.5)
#         self.fc        = nn.Linear(hidden_size * 2, num_classes)

#     def forward(self, x):
#         embedded    = self.dropout(self.embedding(x))
#         _, (h_n, _) = self.lstm(embedded)
#     # Bidirectional: h_n có shape (2, batch, hidden)
#     # Cần concat forward + backward
#         h = torch.cat((h_n[-2], h_n[-1]), dim=1)  # → (batch, hidden*2)
#         return self.fc(self.dropout(h))

#         Sentence
#  ↓
# Embedding
#  ↓
# LSTM đọc sequence
#  ↓
# h_n[-1]
# = vector đại diện cả câu
#  ↓
# Dropout
#  ↓
# FC layer
#  ↓
# logits
#  ↓
# CrossEntropyLoss
# model(x_batch)
#     │
#     └── nn.Module.__call__(x_batch)
#             │
#             └── SentimentLSTM.forward(x_batch)
#                     │
#                     ├── embedded = self.dropout(self.embedding(x))
#                     ├── _, (h_n, _) = self.lstm(embedded)
#                     ├── h = torch.cat((h_n[-2], h_n[-1]), dim=1)
#                     └── return self.fc(self.dropout(h))  ← logits

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        # Layer học cách chấm điểm từng từ
        self.attention = nn.Linear(hidden_size * 2, 1)

    def forward(self, lstm_output):
        # lstm_output shape: (batch, seq_len, hidden*2)
        # Chấm điểm từng bước thời gian
        scores = self.attention(lstm_output)        # → (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)      # → tổng = 1
        # Weighted sum — từ quan trọng đóng góp nhiều hơn
        context = (weights * lstm_output).sum(dim=1) # → (batch, hidden*2)
        return context, weights

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm      = nn.LSTM(embed_dim, hidden_size, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden_size)
        self.dropout   = nn.Dropout(0.5)
        self.fc        = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        embedded         = self.dropout(self.embedding(x))
        lstm_out, _      = self.lstm(embedded)      # lấy ALL output, không chỉ h_n
        context, weights = self.attention(lstm_out) # attention chấm điểm
        return self.fc(self.dropout(context))