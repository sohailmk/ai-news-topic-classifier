from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

def tokenize_function(batch):

    return tokenizer(
        batch["text"],

        truncation=True,

        max_length=64
    )