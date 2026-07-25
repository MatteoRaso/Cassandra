import torch
from torch.optim import adamw
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
import numpy as np


# ==========================================
# Data Parsing Logic (Robust to messy CSV)
# ==========================================

def parse_messy_csv(file_path):
    """
    Parses AI_Human.csv where text may contain commas/newlines
    and entries end with 0.0 or 1.0.
    """
    texts, labels = [], []
    current_text = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            stripped = line.strip()
            if stripped.endswith("0.0") or stripped.endswith("1.0"):
                label = float(stripped[-3:])
                parts = stripped.rsplit(',', 1)
                last_part_text = parts[0] if len(parts) > 1 else ""

                full_text = " ".join(current_text + [last_part_text])
                texts.append(full_text)
                labels.append(label)
                current_text = []
            else:
                current_text.append(line.strip())

    return texts, labels


class TextDataset(Dataset):
    """Custom Dataset for BERT tokenization."""
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)  # Long for CrossEntropy
        }


# ==========================================
# Training Engine
# ==========================================

def train_bert():
    # Hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 2
    LEARNING_RATE = 2e-5
    MAX_LEN = 256
    FILE_PATH = "AI_Human.csv"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {DEVICE}")

    # 1. Load and Parse Data
    print("Parsing messy CSV...")
    texts, labels = parse_messy_csv(FILE_PATH)

    # Split into Train/Val (90/10)
    split_idx = int(len(texts) * 0.9)
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    # 2. Tokenization
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_LEN)
    val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # 3. Initialize Pre-trained Model
    # num_labels=2 for binary classification (AI vs Human)
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased',
        num_labels=2
    ).to(DEVICE)

    optimizer = adamw.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Total training steps for the scheduler
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )

    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        # Training Phase
        model.train()
        total_train_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()

            ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            targets = batch['label'].to(DEVICE)

            outputs = model(ids, attention_mask=mask).logits
            loss = criterion(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_train_loss += loss.item()

        # Validation Phase
        model.eval()
        total_val_loss = 0
        corrects = 0
        with torch.no_grad():
            for batch in val_loader:
                ids = batch['input_ids'].to(DEVICE)
                mask = batch['attention_mask'].to(DEVICE)
                targets = batch['label'].to(DEVICE)

                outputs = model(ids, attention_mask=mask).logits
                loss = criterion(outputs, targets)
                total_val_loss += loss.item()

                # Calculate Accuracy
                preds = torch.argmax(outputs, dim=1)
                corrects += torch.sum(preds == targets).item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        accuracy = corrects / len(val_dataset)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} "
              f"| Val Loss: {avg_val_loss:.4f} | Val Acc: {accuracy:.4f}")

        torch.save(model.state_dict(), "model_" + str(epoch) + ".pt")
    print("Training Complete.")


if __name__ == "__main__":
    train_bert()
