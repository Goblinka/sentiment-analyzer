# Sentiment Analyzer (IMDB)

Python FastAPI sentiment analysis project using Naive Bayes and CountVectorizer.

---

## 📦 Folder structure

sentiment-analyzer/
│── train.py
│── app.py
│── requirements.txt
│── sample_dataset/

- `sample_dataset/` contains a small demo dataset (2-5 reviews per class).
- For the full IMDB dataset: download it from [Stanford IMDB Sentiment Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) and place it in a `dataset/` folder with the same structure.

dataset/
│── train/
│ ├── pos/
│ └── neg/
│── test/
├── pos/
└── neg/


---

## 🛠 Setup

1. Clone repo:

git clone https://github.com/username/sentiment-analyzer.git
cd sentiment-analyzer

2. Create a virtual environment and activate it:

python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows

 3. Install dependencies:

pip install -r requirements.txt

4. Train the model

python train.py

5. Run the FastAPI server:

uvicorn app:app --reload

Open http://127.0.0.1:8000/docs
 for interactive API docs.
