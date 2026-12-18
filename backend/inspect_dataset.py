import pandas as pd

file_path = "dataset/bugs.csv"

df = pd.read_csv(file_path)

print("Dataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check missing/empty descriptions
print("\nEmpty descriptions:")
print((df["Short Description"].fillna("").str.strip() == "").sum())

# Check severity distribution
print("\nSeverity distribution:")
print(df["Severity Label"].value_counts())

# Description length
df["description_length"] = df["Short Description"].fillna("").str.len()

print("\nDescription length statistics:")
print(df["description_length"].describe())

# Show shortest descriptions
print("\nSome shortest descriptions:")
print(
    df[["Short Description", "Severity Label", "description_length"]]
    .sort_values("description_length")
    .head(10)
)

# Show longest descriptions
print("\nSome longest descriptions:")
print(
    df[["Short Description", "Severity Label", "description_length"]]
    .sort_values("description_length", ascending=False)
    .head(10)
)