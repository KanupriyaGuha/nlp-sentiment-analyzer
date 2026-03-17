import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import numpy as np
from model import SentimentClassifier

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def load_data():
    from datasets import load_dataset
    dataset = load_dataset("zeroshot/twitter-financial-news-sentiment")
    texts = list(dataset['train']['text'])
    labels = list(dataset['train']['label'])
    return train_test_split(texts, labels, test_size=0.2, random_state=42)

def train():
    EPOCHS = 3
    BATCH_SIZE = 16
    LR = 2e-5
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    X_train, X_val, y_train, y_val = load_data()

    train_loader = DataLoader(
        SentimentDataset(X_train, y_train, tokenizer),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        SentimentDataset(X_val, y_val, tokenizer),
        batch_size=BATCH_SIZE
    )

    model = SentimentClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                outputs = model(input_ids, attention_mask)
                preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                actuals.extend(batch['label'].numpy())

        f1 = f1_score(actuals, preds, average='weighted')
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"  Model saved (F1: {f1:.4f})")

    print(f"\nBest F1: {best_f1:.4f}")

if __name__ == '__main__':
    train()