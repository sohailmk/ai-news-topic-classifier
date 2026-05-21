from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

import torch

# -------------------
# LOAD MODEL
# -------------------
MODEL_PATH = "models/bert-news"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

# -------------------
# LABELS
# -------------------
labels = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

# -------------------
# PREDICTION FUNCTION
# -------------------
def predict_news(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.nn.functional.softmax(
            outputs.logits,
            dim=-1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=-1
        ).item()

        confidence = probabilities[0][predicted_class].item()

    return {
        "category": labels[predicted_class],
        "confidence": round(confidence * 100, 2)
    }

# -------------------
# TEST
# -------------------
if __name__ == "__main__":

    text = input("Enter news headline: ")

    result = predict_news(text)

    print("\nPredicted Category:", result["category"])

    print("Confidence:", result["confidence"], "%")