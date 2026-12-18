import pandas as pd
import torch
import torch.nn as nn

from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================
# 1. Load Dataset
# =========================

print("Loading dataset...")

df = pd.read_csv("dataset/bugs.csv")

texts = df["Short Description"].astype(str).values
labels = df["Severity Label"].astype(str).values


# =========================
# 2. Encode Labels
# =========================

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

print("\nSeverity classes:")
print(label_encoder.classes_)


# =========================
# 3. Same Train/Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTest samples:", len(X_test))


# =========================
# 4. Load BERT Tokenizer
# =========================

print("\nLoading BERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)


# =========================
# 5. Define BERT Model
# =========================

class BertSeverityModel(nn.Module):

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

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_output = outputs.last_hidden_state[:, 0, :]

        x = self.dropout(cls_output)

        logits = self.classifier(x)

        return logits


# =========================
# 6. Load Trained Model
# =========================

print("\nLoading trained BERT model...")

device = torch.device("cpu")

model = BertSeverityModel(
    num_classes=len(label_encoder.classes_)
)

checkpoint = torch.load(
    "models/bert_bug_severity.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

print("Model loaded successfully!")


# =========================
# 7. Make Predictions
# =========================

print("\nEvaluating BERT...")

predictions = []

batch_size = 8

for i in range(0, len(X_test), batch_size):

    batch_texts = X_test[i:i + batch_size]

    inputs = tokenizer(
        list(batch_texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        predicted = torch.argmax(
            outputs,
            dim=1
        )

    predictions.extend(
        predicted.cpu().numpy()
    )

    if (i // batch_size + 1) % 100 == 0:

        print(
            f"Processed {i + len(batch_texts)}/{len(X_test)} samples"
        )


# =========================
# 8. Evaluation Metrics
# =========================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n==============================")
print("BERT EVALUATION RESULTS")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")


print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0
    )
)


# =========================
# 9. Macro F1
# =========================

report = classification_report(
    y_test,
    predictions,
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0
)

print(
    f"Macro F1: {report['macro avg']['f1-score']:.4f}"
)


# =========================
# 10. Confusion Matrix
# =========================

cm = confusion_matrix(
    y_test,
    predictions
)

print("\nConfusion Matrix:")

print(
    pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )
)

print("\nBERT evaluation completed!")