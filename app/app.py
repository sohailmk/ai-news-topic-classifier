import gradio as gr

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

import torch
import pandas as pd
import matplotlib.pyplot as plt

# =====================
# LOAD MODEL
# =====================
MODEL_PATH = "models/bert-news"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

# =====================
# LABELS
# =====================
labels = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

# =====================
# PREDICTION FUNCTION
# =====================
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
        )[0]

    probs = [
        round(p.item() * 100, 2)
        for p in probabilities
    ]

    predicted_index = torch.argmax(
        probabilities
    ).item()

    predicted_label = labels[predicted_index]

    confidence = probs[predicted_index]

    # =====================
    # DATAFRAME
    # =====================
    df = pd.DataFrame({
        "Category": list(labels.values()),
        "Confidence": probs
    })

    # =====================
    # BAR CHART
    # =====================
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        df["Category"],
        df["Confidence"]
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Confidence %")

    ax.set_title("Prediction Confidence Scores")

    return (
        predicted_label,
        confidence,
        fig
    )

# =====================
# CUSTOM CSS
# =====================
custom_css = """
body {
    background: #0f172a;
}

.gradio-container {
    max-width: 1200px !important;
    margin: auto;
    font-family: 'Segoe UI', sans-serif;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: white;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 18px;
    margin-bottom: 35px;
}

.card {
    background: #111827;
    border-radius: 18px;
    padding: 25px;
    box-shadow: 0 0 20px rgba(0,0,0,0.3);
}

footer {
    visibility: hidden;
}
"""

# =====================
# UI
# =====================
with gr.Blocks(css=custom_css) as demo:

    gr.HTML(
        """
        <div class="main-title">
            AI News Topic Classifier
        </div>

        <div class="subtitle">
            DistilBERT-powered NLP classification dashboard
        </div>
        """
    )

    with gr.Row():

        with gr.Column(scale=2):

            with gr.Group(elem_classes="card"):

                news_input = gr.Textbox(
                    lines=6,
                    placeholder="Enter news headline or article...",
                    label="News Input"
                )

                analyze_btn = gr.Button(
                    "Analyze News",
                    variant="primary"
                )

        with gr.Column(scale=1):

            with gr.Group(elem_classes="card"):

                predicted_category = gr.Textbox(
                    label="Predicted Category"
                )

                confidence_meter = gr.Slider(
                    minimum=0,
                    maximum=100,
                    step=0.1,
                    label="Confidence Score"
                )

    with gr.Row():

        with gr.Column():

            with gr.Group(elem_classes="card"):

                probability_chart = gr.Plot(
                    label="Prediction Analytics"
                )

    analyze_btn.click(
        fn=predict_news,

        inputs=news_input,

        outputs=[
            predicted_category,
            confidence_meter,
            probability_chart
        ]
    )

# =====================
# LAUNCH
# =====================
demo.launch()clear