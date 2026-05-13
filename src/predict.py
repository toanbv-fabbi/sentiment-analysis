import torch
from model import SentimentLSTM
from dataset import clean

def predict(text, model, vocab, max_len=200):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model  = model.to(device)
    model.eval()
    tokens = clean(text)
    ids    = [vocab.get(word, 1) for word in tokens[:max_len]]
    ids   += [0] * (max_len - len(ids))
    x      = torch.tensor(ids).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        pred   = logits.argmax(dim=1).item()
        prob   = torch.softmax(logits, dim=1)
        conf   = prob[0][pred].item() * 100

    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    print(f"'{text}' → {label} ({conf:.1f}%)")
    return pred, conf


if __name__ == "__main__":
    # Load model + vocab
    checkpoint = torch.load('../models/lstm_sentiment.pt')
    vocab      = checkpoint['vocab']

    model = SentimentLSTM(
        vocab_size  = len(vocab),
        embed_dim   = 128,
        hidden_size = 256,
        num_classes = 2
    )
    model.load_state_dict(checkpoint['model'])

    # Test
    predict("this movie was absolutely wonderful", model, vocab)
    predict("terrible movie with awful acting",    model, vocab)
    predict("worst movie i have ever seen",        model, vocab)
    predict("a masterpiece of modern cinema",      model, vocab)