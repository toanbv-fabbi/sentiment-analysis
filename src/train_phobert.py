import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

# ══════════════════════════════════════════════
# BLOCK 1: Load PhoBERT tokenizer
# ══════════════════════════════════════════════
# PhoBERT là BERT được train trên tiếng Việt
# Nhưng để test nhanh, dùng BERT tiếng Anh trước
# Sau đó swap sang PhoBERT cho tiếng Việt

MODEL_NAME = "bert-base-uncased"
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)

print(f"Vocab size: {tokenizer.vocab_size}")

# Test tokenizer
sample = "this movie was absolutely wonderful"
tokens = tokenizer(sample, return_tensors="pt")
print(f"Input IDs: {tokens['input_ids']}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])}")

# ══════════════════════════════════════════════
# BLOCK 2: Dataset class
# ══════════════════════════════════════════════

MAX_LEN = 128  # BERT recommend 128-512

class BERTDataset(Dataset):
    def __init__(self, hf_data, tokenizer, max_len):
        self.samples   = []
        for sample in hf_data:
            encoded = tokenizer(
                sample['text'],
                max_length      = max_len,
                padding         = 'max_length',
                truncation      = True,
                return_tensors  = 'pt'
            )
            self.samples.append((
                encoded['input_ids'].squeeze(0),
                encoded['attention_mask'].squeeze(0),
                torch.tensor(sample['label'])
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# ══════════════════════════════════════════════
# BLOCK 3: Model
# ══════════════════════════════════════════════

class BERTSentiment(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()
        self.bert    = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.fc      = nn.Linear(768, num_classes)  # BERT output = 768 chiều

    def forward(self, input_ids, attention_mask):
        output  = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls     = output.last_hidden_state[:, 0, :] # lấy [CLS] token
        return self.fc(self.dropout(cls))

print("Loading dataset...")
raw = load_dataset("imdb")
# Thêm vào sau khi load dataset
print("Kiểm tra labels:")
labels = [raw['train'][i]['label'] for i in range(20)]
print(labels)


# Thay 2 dòng này
train_data = raw['train'].shuffle(seed=42).select(range(10000))
test_data  = raw['test'].shuffle(seed=42).select(range(2000))

# Kiểm tra lại
labels = [train_data[i]['label'] for i in range(20)]
print(f"Labels: {labels}")

print("Preparing datasets...")
train_dataset = BERTDataset(train_data, tokenizer, MAX_LEN)
test_dataset  = BERTDataset(test_data,  tokenizer, MAX_LEN)
train_loader  = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=16, shuffle=False)
# Kiểm tra 1 sample trong dataset
input_ids, attention_mask, label = train_dataset[0]
print(f"\nLabel: {label}")
print(f"Input IDs shape: {input_ids.shape}")
print(f"Sample text: {raw['train'][0]['text'][:100]}")
# ══════════════════════════════════════════════
# BLOCK 4: Training
# ══════════════════════════════════════════════

device    = torch.device("cpu")
model     = BERTSentiment(MODEL_NAME, num_classes=2).to(device)
# Learning rate nhỏ hơn nhiều cho BERT fine-tuning
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()
# Sau khi khởi tạo model, thêm dòng này
# Freeze toàn bộ BERT — chỉ train fc layer
# Thay vì freeze toàn bộ BERT
# Chỉ freeze 10 layer đầu, unfreeze 2 layer cuối
for i, layer in enumerate(model.bert.encoder.layer):
    if i < 10:  # freeze layer 0-9
        for param in layer.parameters():
            param.requires_grad = False

print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

for epoch in range(5):  # BERT chỉ cần 3-5 epochs
    model.train()
    correct, total, total_loss = 0, 0, 0
    for input_ids, attention_mask, labels in train_loader:
        input_ids      = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels         = labels.to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.3f} | Train Acc: {correct/total*100:.1f}%")

# Evaluation
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for input_ids, attention_mask, labels in test_loader:
        input_ids      = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels         = labels.to(device)
        correct += (model(input_ids, attention_mask).argmax(1) == labels).sum().item()
        total   += labels.size(0)

print(f"\nTest Accuracy: {correct/total*100:.1f}%")