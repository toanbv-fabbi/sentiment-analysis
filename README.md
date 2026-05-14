# Sentiment Analysis with LSTM

Phân tích cảm xúc review phim (positive/negative) sử dụng LSTM.  
Train trên IMDb dataset — **82.6% test accuracy**.

## Demo

> "this movie was absolutely wonderful" → POSITIVE (99.5%)  
> "terrible movie with awful acting" → NEGATIVE (96.8%)

## Approach

- Dataset: IMDb 25k train / 25k test
- Model: Embedding → Bidirectional LSTM → Dropout → Linear
- Vocab: 10,000 từ phổ biến nhất
- Training: 20 epochs, Adam optimizer, lr=0.001

## Results
| Model                        | Train Acc | Test Acc |
|------------------------------|-----------|----------|
| LSTM                         | 92.4%     | 82.6%    |
| Bidirectional LSTM           | 93.0%     | 82.8%    |
| Bidirectional LSTM+Attention | 95.6%     | 82.6%    |
| BERT fine-tuned              | 94.6%     | 87.2%    |

## How to run

### Train
```bash
cd src
python3 train.py
```

### API
```bash
python3 -m uvicorn api:app --reload
# POST http://localhost:8000/predict
# {"text": "your review here"}
```

### Demo UI
```bash
python3 app.py
```

## Stack
- PyTorch
- FastAPI
- Gradio
- HuggingFace Datasets