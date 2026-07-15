import pandas as pd
from datasets import Dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("dataset/quotes.csv")

quotes = df["quote"].dropna().tolist()

dataset = Dataset.from_dict({"text": quotes})

print(f"Total Quotes: {len(dataset)}")

# -----------------------------
# Load Tokenizer
# -----------------------------
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# -----------------------------
# Tokenization
# -----------------------------
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=64,
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# -----------------------------
# Load Model
# -----------------------------
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer))

# -----------------------------
# Data Collator
# -----------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# -----------------------------
# Training Arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="outputs",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    logging_steps=10,
    save_steps=50,
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# -----------------------------
# Start Training
# -----------------------------
print("\nStarting Training...\n")

trainer.train()

# -----------------------------
# Save Model
# -----------------------------
model.save_pretrained("model")
tokenizer.save_pretrained("model")

print("\nTraining Completed Successfully!")