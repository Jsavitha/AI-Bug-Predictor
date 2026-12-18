import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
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

print("Total records:", len(df))


# =========================
# 2. Convert labels to numbers
# =========================

label_encoder = LabelEncoder()

df["label"] = label_encoder.fit_transform(
    df["Severity Label"]
)

print("\nSeverity classes:")

for i, label in enumerate(label_encoder.classes_):
    print(i, "->", label)


# =========================
# 3. Train-test split
# =========================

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


# =========================
# 4. Build vocabulary
# =========================

from collections import Counter

word_counter = Counter()

for text in X_train:

    words = text.lower().split()

    word_counter.update(words)


MAX_VOCAB_SIZE = 20000

word_to_index = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, count in word_counter.most_common(
    MAX_VOCAB_SIZE - 2
):

    word_to_index[word] = len(word_to_index)


print("\nVocabulary size:", len(word_to_index))


# =========================
# 5. Convert text to sequences
# =========================

MAX_LENGTH = 50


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


X_train_seq = np.array([
    text_to_sequence(text)
    for text in X_train
])

X_test_seq = np.array([
    text_to_sequence(text)
    for text in X_test
])


print(
    "\nTraining sequence shape:",
    X_train_seq.shape
)

print(
    "Testing sequence shape:",
    X_test_seq.shape
)


# =========================
# 6. Create PyTorch Dataset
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


train_dataset = BugDataset(
    X_train_seq,
    y_train
)

test_dataset = BugDataset(
    X_test_seq,
    y_test
)


# =========================
# 7. Create DataLoaders
# =========================

BATCH_SIZE = 128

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


# =========================
# 8. Define LSTM model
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
# 9. Create model
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


model = LSTMClassifier(
    vocab_size=len(word_to_index),
    embedding_dim=128,
    hidden_dim=128,
    num_classes=len(label_encoder.classes_)
)

model = model.to(device)


# =========================
# 10. Calculate class weights
# =========================

class_counts = np.bincount(y_train)

class_weights = len(y_train) / (
    len(class_counts) * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)


print("\nClass weights:")

for i, weight in enumerate(class_weights):

    print(
        label_encoder.classes_[i],
        "->",
        round(weight.item(), 4)
    )


# =========================
# 11. Weighted loss function
# =========================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# =========================
# 12. Optimizer
# =========================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# =========================
# 13. Train LSTM
# =========================

EPOCHS = 5

print("\nStarting balanced LSTM training...\n")


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)

        y_batch = y_batch.to(device)


        # Clear previous gradients
        optimizer.zero_grad()


        # Forward pass
        predictions = model(X_batch)


        # Calculate weighted loss
        loss = criterion(
            predictions,
            y_batch
        )


        # Backpropagation
        loss.backward()


        # Update model weights
        optimizer.step()


        total_loss += loss.item()


    average_loss = (
        total_loss / len(train_loader)
    )


    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.4f}"
    )


print("\nBalanced LSTM training completed!")


# =========================
# 14. Save balanced model
# =========================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "word_to_index": word_to_index,
        "label_classes": (
            label_encoder.classes_.tolist()
        ),
        "max_length": MAX_LENGTH
    },
    "models/lstm_bug_severity_balanced.pth"
)


print(
    "\nBalanced LSTM model saved to:"
)

print(
    "models/lstm_bug_severity_balanced.pth"
)