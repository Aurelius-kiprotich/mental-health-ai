import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

# Load data
df = pd.read_csv("data/Combined Data.csv")
df = df[['statement', 'status']].dropna()

# Encode labels
labels = df['status'].unique().tolist()
label2id = {label: i for i, label in enumerate(labels)}
df['label'] = df['status'].map(label2id)

# Split
train_df, test_df = train_test_split(df, test_size=0.2)

# Convert to HuggingFace dataset
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example['statement'], truncation=True, padding='max_length')

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(labels)
)

# Training args
training_args = TrainingArguments(
    output_dir="./models/bert_model",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    logging_dir="./logs",
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train
trainer.train()

# Save
model.save_pretrained("./models/bert_model")
tokenizer.save_pretrained("./models/bert_model")

# Save labels
import json
with open("models/bert_model/labels.json", "w") as f:
    json.dump(label2id, f)