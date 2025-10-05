import os
import pickle

# Check if model and vectorizer exist
if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):
    print("❌ Model or vectorizer not found. Please run 'train.py' first.")
    exit()

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Sample texts to test
samples = [
    "I absolutely loved this movie! The acting was great.",
    "This was the worst film I have ever seen.",
    "An average movie, nothing special.",
    "Fantastic storyline, I would watch it again!"
]

print("📊 Sentiment predictions:\n")
for text in samples:
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    print(f"Text: {text}\nSentiment: {prediction}\n")
