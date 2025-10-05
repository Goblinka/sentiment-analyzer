import os
import glob
import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# Putanja do IMDB dataset-a
dataset_folder = r"C:\Users\Aleks\Downloads\aclImdb_v1.tar\aclImdb_v1\aclImdb"
train_folder = os.path.join(dataset_folder, "train")
test_folder = os.path.join(dataset_folder, "test")

# ---------------------------
# Treniranje modela
# ---------------------------
if not (os.path.exists("model.pkl") and os.path.exists("vectorizer.pkl")):
    print("❗ Model ne postoji, treniram novi model...")

    texts = []
    labels = []

    for sentiment in ["pos", "neg"]:
        folder_path = os.path.join(train_folder, sentiment)
        files = glob.glob(os.path.join(folder_path, "*.txt"))
        for file in files:
            with open(file, "r", encoding="utf-8") as f:
                texts.append(f.read())
                labels.append(sentiment)

    df_train = pd.DataFrame({"text": texts, "label": labels})
    print(f"Učitano {len(df_train)} recenzija")

    # Vectorizer i treniranje
    vectorizer = CountVectorizer()
    X_train_vec = vectorizer.fit_transform(df_train["text"])

    model = MultinomialNB()
    model.fit(X_train_vec, df_train["label"])

    # Sačuvaj model & vectorizer
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("✅ Model treniran i sačuvan")
else:
    print("✅ Model već postoji, učitavam ga...")
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

# ---------------------------
# Evaluacija na test skupu
# ---------------------------
test_texts = []
test_labels = []

for sentiment in ["pos", "neg"]:
    folder_path = os.path.join(test_folder, sentiment)
    files = glob.glob(os.path.join(folder_path, "*.txt"))
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            test_texts.append(f.read())
            test_labels.append(sentiment)

df_test = pd.DataFrame({"text": test_texts, "label": test_labels})

X_test_vec = vectorizer.transform(df_test["text"])
y_pred = model.predict(X_test_vec)
acc = accuracy_score(df_test["label"], y_pred)

print(f"📊 Tačnost modela na test skupu: {acc*100:.2f}%")

# ---------------------------
# FastAPI setup
# ---------------------------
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

# ---------------------------
# Pokretanje servera
# ---------------------------
if __name__ == "__main__":
    uvicorn.run("run:app", host="127.0.0.1", port=8000, reload=True)
