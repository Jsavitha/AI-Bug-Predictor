import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import Dataset, DataLoader


# ==========================================
# 1. Load dataset
# ==========================================

file_path = "dataset/bugs.csv"

df = pd.read_csv(file_path)

df = df[["Short Description", "Severity Label"]]

df["Short Description"] = (
    df["Short Description"]
    .astype(str)
    .str.strip()
)

df["Severity Label"] = (
    df["Severity Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[df["Short Description"] != ""]

print("Total records:", len(df))


# ==========================================
# 2. Encode severity labels
# ==========================================

label_encoder = LabelEncoder()

df["label"] = label_encoder.fit_transform(
    df["Severity Label"]
)

print("\nSeverity classes:")

for i, label in enumerate(label_encoder.classes_):
    print(i, "->", label)


# ==========================================
# 3. Train-test split
# ==========================================

X = df["Short Description"].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. Use a small training sample
# ==========================================

TRAIN_SAMPLE_SIZE = 10000

X_train_small, _, y_train_small, _ = train_test_split(
    X_train,
    y_train,
    train_size=TRAIN_SAMPLE_SIZE,
    random_state=42,
    stratify=y_train
)

print(
    "\nBERT training samples:",
    len(X_train_small)
)


# ==========================================
# 5. Load BERT tokenizer
# ==========================================

print("\nLoading BERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

print("Tokenizer loaded!")


# ==========================================
# 6. Create Dataset
# ==========================================

class BugDataset(Dataset):

    def __init__(self, texts, labels):

        self.texts = texts
        self.labels = labels

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        text = str(self.texts[index])

        label = self.labels[index]

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                label,
                dtype=torch.long
            )
        }


train_dataset = BugDataset(
    X_train_small,
    y_train_small
)

test_dataset = BugDataset(
    X_test,
    y_test
)


# ==========================================
# 7. DataLoaders
# ==========================================

BATCH_SIZE = 8

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDataLoaders created!")


# ==========================================
# 8. Define BERT classifier
# ==========================================

class BERTClassifier(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.bert = AutoModel.from_pretrained(
            "bert-base-uncased"
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            768,
            num_classes
        )

    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]

        cls_output = self.dropout(
            cls_output
        )

        logits = self.classifier(
            cls_output
        )

        return logits


# ==========================================
# 9. Create model
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


model = BERTClassifier(
    num_classes=len(label_encoder.classes_)
)

model = model.to(device)


# ==========================================
# 10. Loss and optimizer
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)


# ==========================================
# 11. Train BERT
# ==========================================

EPOCHS = 2

print("\nStarting BERT training...\n")


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for batch_index, batch in enumerate(
        train_loader
    ):

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch["labels"].to(device)


        optimizer.zero_grad()


        logits = model(
            input_ids,
            attention_mask
        )


        loss = criterion(
            logits,
            labels
        )


        loss.backward()

        optimizer.step()


        total_loss += loss.item()


        # Show progress
        if (batch_index + 1) % 100 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Batch {batch_index + 1}/"
                f"{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )


    average_loss = (
        total_loss / len(train_loader)
    )

    print(
        f"\nEpoch {epoch + 1} completed "
        f"| Average Loss: "
        f"{average_loss:.4f}\n"
    )


print("BERT training completed!")


# ==========================================
# 12. Save model
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "label_classes": (
            label_encoder.classes_.tolist()
        )
    },
    "models/bert_bug_severity.pth"
)

print(
    "\nBERT model saved to:"
)

print(
    "models/bert_bug_severity.pth"
)