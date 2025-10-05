import os
import glob
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
import sys

# Dataset folder (relative path)
dataset_folder = "sample_dataset"
train_folder = os.path.join(dataset_folder, "train")

# Check if dataset exists
if not os.path.exists(train_folder):
    print(f"❌ Train folder not found: {train_folder}")
    print("Please make sure 'sample_dataset/train/pos' and 'sample_dataset/train/neg' exist.")
    sys.exit()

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
print(f"Loaded {len(df_train)} reviews")

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(df_train["text"])

model = MultinomialNB()
model.fit(X_train_vec, df_train["label"])

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained and saved")
