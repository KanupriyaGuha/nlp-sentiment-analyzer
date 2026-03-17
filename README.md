# NLP Sentiment Analyzer

Fine-tuned BERT model for 3-class sentiment classification (positive / neutral / negative) on financial and job market text.

## Results
- **F1 Score: 88.14%** (weighted)
- **Model:** BERT-base-uncased fine-tuned on Twitter Financial News Sentiment dataset
- **Classes:** Positive, Neutral, Negative

## Project Structure
```
nlp-sentiment-analyzer/
├── src/
│   ├── model.py      # BERT classifier architecture
│   ├── train.py      # Training pipeline
│   └── api.py        # FastAPI REST endpoint
├── app.py            # Gradio web interface
└── requirements.txt
```

## Tech Stack
Python, PyTorch, HuggingFace Transformers, FastAPI, Gradio

## Run Locally
```bash
pip install -r requirements.txt
python src/train.py
python app.py
```

## Live Demo
🚀 https://huggingface.co/spaces/KanupriyaGuha/nlp-sentiment-analyzer
