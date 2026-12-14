# 🎬 CineRead — Movie Review Sentiment Analyser
**NLP College Project · N-gram Modeling · Python + Flask + HTML/CSS/JS**

---

## 📌 Project Overview

This project classifies movie reviews as **Positive** or **Negative** using:

- **N-gram TF-IDF** (Unigram + Bigram) feature extraction
- **Logistic Regression** classifier
- **NLTK** for text preprocessing (stopword removal, Porter stemming)
- **Flask** REST API backend
- **HTML / CSS / JavaScript** frontend

**Expected accuracy: ~89–91%** on IMDb 50K dataset.

---

## 📁 Folder Structure

```
movie-sentiment/
├── backend/
│   ├── app.py              ← Flask API server
│   ├── train_model.py      ← Training script
│   ├── model.pkl           ← (generated after training)
│   └── vectorizer.pkl      ← (generated after training)
├── frontend/
│   ├── index.html          ← Web UI
│   ├── style.css           ← Styles
│   └── script.js           ← Frontend logic
├── dataset/
│   └── IMDB Dataset.csv    ← (you download this)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run (Step by Step)

### Step 1 — Download the Dataset

1. Go to: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
2. Download `IMDB Dataset.csv`
3. Place it inside the `dataset/` folder

### Step 2 — Install Python Libraries

Open terminal / command prompt in the project folder:

```bash
pip install -r requirements.txt
```

### Step 3 — Train the Model

```bash
cd backend
python train_model.py
```

This will:
- Preprocess all 50,000 reviews
- Train the N-gram TF-IDF + Logistic Regression model
- Print accuracy, precision, recall, F1-score
- Save `model.pkl` and `vectorizer.pkl`

**Takes about 2–3 minutes.**

### Step 4 — Start the Flask Server

```bash
python app.py
```

You should see:
```
 * Running on http://127.0.0.1:5000
```

### Step 5 — Open the Web App

Open your browser and go to:
```
http://127.0.0.1:5000
```

---

## 🔌 API Reference

### POST `/predict`

**Request:**
```json
{ "review": "The movie was absolutely brilliant!" }
```

**Response:**
```json
{
  "sentiment": "positive",
  "label": "Positive 😊",
  "confidence": 94.73,
  "top_positive": ["brilliant", "absolut brilliant", "great perform"],
  "top_negative": [],
  "word_count": 6
}
```

### GET `/health`
Returns `{ "status": "ok" }` to confirm the server is running.

---

## 📊 How N-gram Modeling Works

| Term | Example |
|------|---------|
| Unigram (1-gram) | "brilliant", "awful", "boring" |
| Bigram (2-gram) | "not good", "highly recommend", "waste time" |

Using both captures **context** that single words miss. For example:
- "not good" is very different from "good"
- "waste of time" is a strong negative signal as a bigram

**TF-IDF** (Term Frequency–Inverse Document Frequency) weights terms by how distinctive they are across all reviews — common words like "the" get low weight even if they appear often.

---

## 🧪 Evaluation Metrics

After training, the script prints:

| Metric | Description |
|--------|-------------|
| Accuracy | % of reviews correctly classified |
| Precision | Of predicted positives, how many are truly positive |
| Recall | Of actual positives, how many were found |
| F1-Score | Harmonic mean of precision and recall |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| NLP / ML | Python, NLTK, scikit-learn |
| Backend API | Flask, Flask-CORS |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Dataset | IMDb 50K Movie Reviews (Kaggle) |

---

## 👤 Author

College NLP Project — Building Movie Review Sentiment Using N-gram Modeling
