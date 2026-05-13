import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from collections import Counter
from datasets import load_dataset

from model import SentimentLSTM
from dataset import SentimentDataset, clean
device = torch.device("cpu")

print(f"Using device: {device}")
# Config
MAX_VOCAB = 10000
MAX_LEN   = 100
EMBED_DIM = 128
HIDDEN    = 256
EPOCHS    = 20
LR        = 0.001
BATCH     = 32

# Load data
print("Loading dataset...")
raw = load_dataset("imdb")

# Build vocab
print("Building vocab...")
all_words = []
for sample in raw['train']:
    all_words.extend(clean(sample['text']))

word_counts = Counter(all_words)
vocab = {'<PAD>': 0, '<UNK>': 1}
for word, _ in word_counts.most_common(MAX_VOCAB):
    vocab[word] = len(vocab)

print(f"Vocab size: {len(vocab)}")

# Dataset & Dataloader
print("Preparing datasets...")
train_dataset = SentimentDataset(raw['train'], vocab, MAX_LEN)
test_dataset  = SentimentDataset(raw['test'],  vocab, MAX_LEN)
train_loader  = DataLoader(train_dataset, batch_size=BATCH, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH, shuffle=False)

# Model
model     = SentimentLSTM(len(vocab), EMBED_DIM, HIDDEN, num_classes=2)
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

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Training loop
for epoch in range(EPOCHS):
    model.train()
    correct, total, total_loss = 0, 0, 0
    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        logits = model(x_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (logits.argmax(1) == y_batch).sum().item()
        total      += y_batch.size(0)
    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.3f} | Train Acc: {correct/total*100:.1f}%")

# Evaluation
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits  = model(x_batch)
        correct += (logits.argmax(1) == y_batch).sum().item()
        total   += y_batch.size(0)
print(f"\nTest Accuracy: {correct/total*100:.1f}%")

# Save model + vocab
torch.save({'model': model.state_dict(), 'vocab': vocab}, '../models/lstm_sentiment.pt')
print("Model saved to models/lstm_sentiment.pt")