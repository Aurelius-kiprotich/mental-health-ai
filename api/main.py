from fastapi import FastAPI
from src.interface import predict
from src.risk_analysis import risk_level

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Mental Health AI API is running"}

@app.post("/predict")
def get_prediction(text: str):
    label, confidence = predict(text)
    risk = risk_level(label)

    return {
        "prediction": label,
        "confidence": round(confidence, 3),
        "risk": risk
    }