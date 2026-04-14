# 🧠 Mental Health AI

An AI-powered mental health sentiment analysis system using BERT.

## Features
- BERT-based NLP model
- Suicide risk detection
- Confidence scoring
- Streamlit chat UI
- FastAPI backend

## Run Locally

### Train Model
python src/train_bert.py

### Run API
uvicorn api.main:app --reload

### Run App
streamlit run app/streamlit_app.py