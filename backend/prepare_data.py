import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
file_path = "dataset/bugs.csv"
df = pd.read_csv(file_path)

# Keep only the columns we need
df = df[["Short Description", "Severity Label"]]

# Remove accidental leading/trailing spaces
df["Short Description"] = df["Short Description"].str.strip()
df["Severity Label"] = df["Severity Label"].str.strip().str.lower()

# Remove rows with empty descriptions
df = df[df["Short Description"] != ""]

print("Total records:", len(df))

print("\nClass distribution:")
print(df["Severity Label"].value_counts())

# Split into training and testing data
X = df["Short Description"]
y = df["Severity Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())