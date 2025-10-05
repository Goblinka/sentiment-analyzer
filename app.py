from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import os
import sys

# Check if model exists
if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):
    print("❌ Model or vectorizer not found. Please run 'train.py' first.")
    sys.exit()

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

app = FastAPI(title="Sentiment Analyzer API")

class TextInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Welcome to Sentiment Analyzer API 🚀"}

@app.post("/predict")
def predict_sentiment(input: TextInput):
    text_vec = vectorizer.transform([input.text])
    prediction = model.predict(text_vec)[0]
    return {"text": input.text, "sentiment": prediction}
