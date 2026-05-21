from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

import numpy as np
import evaluate
import torch

from src.preprocess import tokenize_function

# -------------------
# 1. LOAD DATASET
# -------------------
print("Loading AG News dataset...")

dataset = load_dataset("ag_news")

# -------------------
# 2. REDUCE DATASET SIZE
# -------------------
train_dataset = dataset["train"].shuffle(seed=42).select(range(30000))
test_dataset = dataset["test"].select(range(3000))

# -------------------
# 3. TOKENIZE
# -------------------
print("Tokenizing dataset...")

tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_train = tokenized_train.rename_column(
    "label",
    "labels"
)

tokenized_test = tokenized_test.rename_column(
    "label",
    "labels"
)

tokenized_train.set_format("torch")
tokenized_test.set_format("torch")

# -------------------
# 4. TOKENIZER
# -------------------
MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

# -------------------
# 5. DATA COLLATOR
# -------------------
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# -------------------
# 6. LOAD MODEL
# -------------------
print("Loading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=4
)

# -------------------
# 7. DEVICE
# -------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")

# -------------------
# 8. METRICS
# -------------------
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

# -------------------
# 9. COMPUTE METRICS
# -------------------
def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    acc = accuracy.compute(
        predictions=predictions,
        references=labels
    )

    f1_score = f1.compute(
        predictions=predictions,
        references=labels,
        average="weighted"
    )

    return {
        "accuracy": acc["accuracy"],
        "f1": f1_score["f1"]
    }

# -------------------
# 10. TRAINING SETTINGS
# -------------------
training_args = TrainingArguments(
    output_dir="models/results",

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,

    num_train_epochs=2,

    weight_decay=0.01,

    logging_steps=100,

    save_total_limit=1,

    fp16=torch.cuda.is_available(),

    report_to="none"
)

# -------------------
# 11. TRAINER
# -------------------
trainer = Trainer(
    model=model,

    args=training_args,

    train_dataset=tokenized_train,

    eval_dataset=tokenized_test,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)

# -------------------
# 12. TRAIN
# -------------------
print("Starting optimized training...")

trainer.train()

# -------------------
# 13. SAVE MODEL
# -------------------
print("Saving model...")

model.save_pretrained(
    "models/bert-news"
)

tokenizer.save_pretrained(
    "models/bert-news"
)

# -------------------
# 14. FINAL EVALUATION
# -------------------
results = trainer.evaluate()

print("\nFinal Results:")
print(results)

print("\nTraining complete successfully.")