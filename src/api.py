import torch
from fastapi import FastAPI
from pydantic import BaseModel

from model import SentimentLSTM
from dataset import clean

# ── Load model ──────────────────────────────
checkpoint = torch.load('../models/lstm_sentiment.pt', weights_only=False)
vocab      = checkpoint['vocab']

model = SentimentLSTM(
    vocab_size  = len(vocab),
    embed_dim   = 128,
    hidden_size = 256,
    num_classes = 2
)
model.load_state_dict(checkpoint['model'])
model.eval()

# ── API ─────────────────────────────────────
app = FastAPI()

class Request(BaseModel):
    text: str

class Response(BaseModel):
    label:      str
    confidence: float

@app.get("/")
def root():
    return {"message": "Sentiment Analysis API", "status": "ok"}

@app.post("/predict", response_model=Response)
def predict(req: Request):
    tokens = clean(req.text)
    ids    = [vocab.get(w, 1) for w in tokens[:100]]
    ids   += [0] * (100 - len(ids))
    x      = torch.tensor(ids).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        pred   = logits.argmax(dim=1).item()
        conf   = torch.softmax(logits, dim=1)[0][pred].item() * 100

    return Response(
        label      = "POSITIVE" if pred == 1 else "NEGATIVE",
        confidence = round(conf, 1)
    )