import re
import torch
from torch.utils.data import Dataset

def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', ' ', text)
    return text.split()

class SentimentDataset(Dataset):
    def __init__(self, hf_data, vocab, max_len):
        self.samples = []
        for sample in hf_data:
            tokens = clean(sample['text'])
            ids    = [vocab.get(word, 1) for word in tokens[:max_len]]
            ids   += [0] * (max_len - len(ids))
            tuple = (
                torch.tensor(ids),
                torch.tensor(sample['label'])
            )
            self.samples.append((
                torch.tensor(ids),
                torch.tensor(sample['label'])
            ))
            print(f"\n HHHHHHH: {tuple}")
       

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]