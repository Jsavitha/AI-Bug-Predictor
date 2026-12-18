from transformers import AutoTokenizer, AutoModel

print("Loading BERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

print("Tokenizer loaded!")

print("Loading BERT model...")

model = AutoModel.from_pretrained(
    "bert-base-uncased"
)

print("BERT model loaded!")


# Test bug description
text = "NullPointerException occurs when opening the file"

inputs = tokenizer(
    text,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=64
)

print("\nInput tokens:")
print(inputs["input_ids"].shape)

print("\nRunning BERT...")

outputs = model(**inputs)

print("\nBERT output shape:")
print(outputs.last_hidden_state.shape)

print("\nBERT test completed successfully!")