import gradio as gr
import torch
from transformers import BertTokenizer
import sys
sys.path.append('src')
from model import SentimentClassifier

device = torch.device('cpu')

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = SentimentClassifier()
model.load_state_dict(torch.load('src/best_model.pt', map_location=device))
model.eval()

LABELS = {0: 'negative', 1: 'neutral', 2: 'positive'}
COLORS = {'positive': '🟢', 'neutral': '🟡', 'negative': '🔴'}

def predict(text):
    if not text.strip():
        return "Please enter some text."
    encoding = tokenizer(
        text,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

    sentiment = LABELS[pred]
    return f"{COLORS[sentiment]} {sentiment.upper()} (confidence: {confidence:.2%})"

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        placeholder="Enter a financial or job market sentence...",
        label="Input Text",
        lines=3
    ),
    outputs=gr.Textbox(label="Sentiment"),
    title="NLP Sentiment Analyzer",
    description="Fine-tuned BERT model for 3-class sentiment classification (positive / neutral / negative)",
    examples=[
        ["The company reported record profits this quarter."],
        ["The meeting was rescheduled to next week."],
        ["Layoffs are expected across multiple departments."]
    ]
)

if __name__ == '__main__':
    demo.launch()