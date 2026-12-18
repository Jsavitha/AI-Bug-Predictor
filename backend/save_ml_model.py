import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder


print("Loading dataset...")

df = pd.read_csv("dataset/bugs.csv")

texts = df["Short Description"].astype(str)
labels = df["Severity Label"].astype(str)


# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

print("Classes:")
print(label_encoder.classes_)


# Train/test split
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


# Train Logistic Regression
print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)


# Save everything
print("\nSaving model files...")

joblib.dump(
    model,
    "models/bug_severity_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)


print("\n================================")
print("MODEL SAVING COMPLETED!")
print("================================")

print("\nSaved files:")

print("models/bug_severity_model.pkl")
print("models/tfidf_vectorizer.pkl")
print("models/label_encoder.pkl")