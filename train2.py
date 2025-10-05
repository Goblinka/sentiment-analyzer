import os
import glob
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Folder sa dataset-om
dataset_folder = r"C:\Users\Aleks\Downloads\aclImdb_v1.tar\aclImdb_v1\aclImdb"  # promeni po potrebi
train_folder = os.path.join(dataset_folder, "train")

texts = []
labels = []

# Prolazi kroz pos i neg foldere
for sentiment in ["pos", "neg"]:
    folder_path = os.path.join(train_folder, sentiment)
    files = glob.glob(os.path.join(folder_path, "*.txt"))
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            texts.append(f.read())
            labels.append(sentiment)

# Kreiraj DataFrame
df_train = pd.DataFrame({"text": texts, "label": labels})
print(f"Učitano {len(df_train)} recenzija")
print(df_train.head())

# Vectorizer
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(df_train["text"])

# Train model
model = MultinomialNB()
model.fit(X_train_vec, df_train["label"])

# Save model & vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained and saved")
