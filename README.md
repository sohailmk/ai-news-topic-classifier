# News Topic Classifier Using DistilBERT

## Objective

This project fine-tunes a transformer-based NLP model to classify news headlines into topic categories.

The model predicts one of the following categories:

- World
- Sports
- Business
- Sci/Tech

The project was developed as part of the AI/ML Engineering Internship at DevelopersHub Corporation.

---

## Dataset

Dataset used:
AG News Dataset from Hugging Face Datasets

Dataset size:
- Training samples: 120,000
- Testing samples: 7,600

---

## Technologies Used

- Python
- Hugging Face Transformers
- Hugging Face Datasets
- PyTorch
- DistilBERT
- Gradio
- Scikit-learn
- Evaluate

---

## Project Structure

```text
task_01_bert_news_classifier/
│
├── app/
│   └── app.py
│
├── models/
│   └── bert-news/
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── infer.py
│
├── requirements.txt
├── README.md
```

---

## Features

- Transformer-based NLP classification
- DistilBERT fine-tuning
- Automatic tokenization and preprocessing
- Accuracy and F1-score evaluation
- Interactive Gradio web interface
- Top-3 prediction confidence scores

---

## Model Training

The model was trained using:
- DistilBERT Transformer
- Hugging Face Trainer API
- Dynamic padding
- Cross-entropy classification loss

Evaluation metrics:
- Accuracy
- Weighted F1-score

---

## Example Predictions

Input:
```text
Pakistan wins cricket series against Australia
```

Prediction:
```text
Sports
```

---

## How to Run

### 1. Activate Virtual Environment

Windows:
```bash
venv\Scripts\activate
```

---

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

---

### 3. Train Model

```bash
python -m src.train
```

---

### 4. Run Inference

```bash
python -m src.infer
```

---

### 5. Launch Gradio App

```bash
python app/app.py
```

---

## Internship Task Coverage

This project satisfies the following internship requirements:

- Dataset loading and preprocessing
- Transformer fine-tuning
- Evaluation using Accuracy and F1-score
- Live deployment using Gradio
- Model saving and inference pipeline

---

## Author

Lalm Jackson
AI/ML Engineering Intern
DevelopersHub Corporation