from fastapi import FastAPI
from pydantic import BaseModel
import pickle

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
