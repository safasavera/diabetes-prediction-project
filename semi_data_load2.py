# ------------------------------------------
# semi_data_load2.py (Windows-Compatible, CPU-Friendly)
# ------------------------------------------

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
import os
import pandas as pd

# ------------------------------------------
# Device
# ------------------------------------------
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f"Using device: {device}")

# ------------------------------------------
# Dataset Class (for prediction)
# ------------------------------------------
class DiabetesDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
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
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ------------------------------------------
# Hyperparameters
# ------------------------------------------
MAX_LEN = 128

# ------------------------------------------
# Paths (Windows-Friendly)
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

dataset_path = os.path.join(BASE_DIR, "semi_structured_dataset.csv")
model_dir = os.path.join(BASE_DIR, "bert_diabetes_model")

# ------------------------------------------
# Load Trained Model & Tokenizer
# ------------------------------------------
tokenizer = BertTokenizer.from_pretrained(model_dir)
model = BertForSequenceClassification.from_pretrained(model_dir)
model.to(device)
model.eval()
print("✅ Model and tokenizer loaded successfully!")

# ------------------------------------------
# OPTIONAL: Training Loop (Commented Out)
# ------------------------------------------
"""
# Uncomment below section ONLY if you want to retrain

df = pd.read_csv(dataset_path)
df['sentence'] = df['sentence'].fillna("")
df['label'] = df['label'].astype(int)

from sklearn.model_selection import train_test_split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['sentence'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42
)

train_dataset = DiabetesDataset(train_texts, train_labels, tokenizer, MAX_LEN)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=2e-5)

EPOCHS = 1
GRAD_ACCUM_STEPS = 4

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    for i, batch in enumerate(train_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / GRAD_ACCUM_STEPS
        total_loss += loss.item() * GRAD_ACCUM_STEPS
        loss.backward()

        if (i + 1) % GRAD_ACCUM_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
"""

# ------------------------------------------
# Prediction Function
# ------------------------------------------
def predict_from_file(file_path, model=model, tokenizer=tokenizer, max_len=128, batch_size=16):
    """
    CSV or semi-structured text file (.txt) se predictions nikalne ka function.
    """
    # File type check
    if file_path.endswith('.csv'):
        df_upload = pd.read_csv(file_path)
    elif file_path.endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        df_upload = pd.DataFrame({'sentence': [line.strip() for line in lines]})
    else:
        raise ValueError("File format not supported. Only .csv or .txt allowed.")

    df_upload['sentence'] = df_upload['sentence'].fillna("")

    # Dataset and DataLoader
    pred_dataset = DiabetesDataset(
        texts=df_upload['sentence'].tolist(),
        labels=[0]*len(df_upload),
        tokenizer=tokenizer,
        max_len=max_len
    )
    pred_loader = DataLoader(pred_dataset, batch_size=batch_size)

    # Prediction
    model.eval()
    predictions = []

    with torch.no_grad():
        for i, batch in enumerate(pred_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().numpy())

            # Progress
            if (i+1) % 10 == 0 or (i+1) == len(pred_loader):
                print(f"Batch {i+1}/{len(pred_loader)} processed | Total predictions: {len(predictions)}")

    df_upload['predicted_label'] = predictions
    print("✅ Prediction completed!")
    return df_upload
