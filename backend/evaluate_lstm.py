import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from torch.utils.data import Dataset, DataLoader


# =========================
# 1. Load dataset
# =========================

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


# =========================
# 2. Load saved model data
# =========================

checkpoint = torch.load(
    "models/lstm_bug_severity_balanced.pth",
    map_location="cpu",
    weights_only=False
)

word_to_index = checkpoint["word_to_index"]
label_classes = checkpoint["label_classes"]
MAX_LENGTH = checkpoint["max_length"]


# =========================
# 3. Prepare test data
# =========================

X = df["Short Description"].values
y_text = df["Severity Label"].values


label_to_index = {
    label: i
    for i, label in enumerate(label_classes)
}

y = np.array([
    label_to_index[label]
    for label in y_text
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =========================
# 4. Convert text to sequences
# =========================

def text_to_sequence(text):

    words = text.lower().split()

    sequence = []

    for word in words[:MAX_LENGTH]:

        sequence.append(
            word_to_index.get(word, 1)
        )

    while len(sequence) < MAX_LENGTH:

        sequence.append(0)

    return sequence


X_test_seq = np.array([
    text_to_sequence(text)
    for text in X_test
])


# =========================
# 5. Dataset
# =========================

class BugDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.long
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


test_dataset = BugDataset(
    X_test_seq,
    y_test
)


test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)


# =========================
# 6. Define LSTM model
# =========================

class LSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_dim,
            num_classes
        )

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(
            embedded
        )

        last_hidden = hidden[-1]

        output = self.fc(last_hidden)

        return output


# =========================
# 7. Load model
# =========================

model = LSTMClassifier(
    vocab_size=len(word_to_index),
    embedding_dim=128,
    hidden_dim=128,
    num_classes=len(label_classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# =========================
# 8. Make predictions
# =========================

all_predictions = []

all_actual = []


with torch.no_grad():

    for X_batch, y_batch in test_loader:

        predictions = model(X_batch)

        predicted_labels = torch.argmax(
            predictions,
            dim=1
        )

        all_predictions.extend(
            predicted_labels.numpy()
        )

        all_actual.extend(
            y_batch.numpy()
        )


# =========================
# 9. Evaluation
# =========================

accuracy = accuracy_score(
    all_actual,
    all_predictions
)

print("\n==============================")
print("LSTM EVALUATION")
print("==============================")

print(
    f"\nAccuracy: {accuracy:.4f}"
)


print("\nClassification Report:")

print(
    classification_report(
        all_actual,
        all_predictions,
        target_names=label_classes,
        digits=4,
        zero_division=0
    )
)


# =========================
# 10. Confusion Matrix
# =========================

cm = confusion_matrix(
    all_actual,
    all_predictions
)

print("\nConfusion Matrix:")

print(
    pd.DataFrame(
        cm,
        index=label_classes,
        columns=label_classes
    )
)