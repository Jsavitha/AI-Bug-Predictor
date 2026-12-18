import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("Loading dataset...")

df = pd.read_csv("dataset/bugs.csv")

texts = df["Short Description"].astype(str)
labels = df["Severity Label"].astype(str)


# Encode severity labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

print("\nClasses:")
print(label_encoder.classes_)


# Train/Test split
X_train_text, X_test_text, y_train, y_test = train_test_split(
    texts,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# TF-IDF
print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)


print("Training samples:", X_train.shape[0])
print("Features:", X_train.shape[1])


# Balanced Logistic Regression
print("\nTraining balanced Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# Predictions
print("\nMaking predictions...")

y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("BALANCED ML RESULTS")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")


# Classification report
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0
    )
)


# Macro F1
report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0
)

print(
    f"Macro F1: {report['macro avg']['f1-score']:.4f}"
)


# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")

print(
    pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )
)

print("\nBalanced ML evaluation completed!")