from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import json

# Load model
model_path = "models/bert_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

with open(f"{model_path}/labels.json") as f:
    label2id = json.load(f)

id2label = {v: k for k, v in label2id.items()}

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)
    
    return id2label[pred.item()], confidence.item()