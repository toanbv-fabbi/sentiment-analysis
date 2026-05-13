import torch
import gradio as gr

from model import SentimentLSTM
from dataset import clean

# Load model
checkpoint = torch.load('../models/lstm_sentiment.pt', weights_only=False)
vocab      = checkpoint['vocab']

model = SentimentLSTM(len(vocab), 128, 256, 2)
model.load_state_dict(checkpoint['model'])
model.eval()

def predict(text):
    tokens = clean(text)
    ids    = [vocab.get(w, 1) for w in tokens[:100]]
    ids   += [0] * (100 - len(ids))
    x      = torch.tensor(ids).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        pred   = logits.argmax(dim=1).item()
        conf   = torch.softmax(logits, dim=1)[0][pred].item() * 100

    label = "POSITIVE 😊" if pred == 1 else "NEGATIVE 😞"
    return f"{label} ({conf:.1f}%)"

gr.Interface(
    fn          = predict,
    inputs      = gr.Textbox(placeholder="Enter a movie review..."),
    outputs     = gr.Textbox(label="Sentiment"),
    title       = "Movie Sentiment Analysis",
    description = "LSTM model trained on IMDb 25k reviews — 82.6% accuracy",
    examples    = [
        ["this movie was absolutely wonderful"],
        ["terrible movie with awful acting"],
        ["a masterpiece of modern cinema"],
    ]
).launch()