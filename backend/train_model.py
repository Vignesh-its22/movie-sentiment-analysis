"""
train_model.py
==============
Trains a Movie Review Sentiment Classifier using N-gram modeling.

Steps:
  1. Load the IMDb dataset (IMDB Dataset.csv)
  2. Preprocess text (lowercase, remove HTML, punctuation, stopwords)
  3. Extract N-gram features (Unigram + Bigram) using TF-IDF vectorizer
  4. Train a Logistic Regression classifier
  5. Evaluate accuracy, precision, recall, F1-score
  6. Save model.pkl and vectorizer.pkl for Flask API

Usage:
  python train_model.py
"""

import os
import re
import pickle
import pandas as pd
import numpy as np
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)

# ── Download NLTK data ────────────────────────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'IMDB Dataset.csv')
MODEL_PATH   = os.path.join(BASE_DIR, 'model.pkl')
VEC_PATH     = os.path.join(BASE_DIR, 'vectorizer.pkl')

# ── Text Preprocessing ────────────────────────────────────────────────────────
stemmer   = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text: str) -> str:
    """
    Clean and normalize a review string.
      - Lowercase
      - Strip HTML tags
      - Remove non-alphabetic characters
      - Remove stopwords
      - Apply Porter stemming
    """
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)          # remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)         # keep only letters
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# ── Load Dataset ──────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)

# Expected columns: 'review', 'sentiment'  (positive / negative)
df = df[['review', 'sentiment']].dropna()
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
df = df.dropna(subset=['sentiment'])

print(f"  Total samples : {len(df)}")
print(f"  Positive      : {df['sentiment'].sum()}")
print(f"  Negative      : {len(df) - df['sentiment'].sum()}")

# ── Preprocess ────────────────────────────────────────────────────────────────
print("Preprocessing reviews (this may take ~1–2 minutes)...")
df['clean'] = df['review'].apply(preprocess)

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['clean'], df['sentiment'],
    test_size=0.2, random_state=42, stratify=df['sentiment']
)
print(f"  Train samples : {len(X_train)}")
print(f"  Test  samples : {len(X_test)}")

# ── N-gram TF-IDF Vectorizer (Unigram + Bigram) ───────────────────────────────
print("Fitting TF-IDF N-gram vectorizer (1,2)-grams...")
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),   # unigrams AND bigrams
    max_features=50_000,  # top 50 k features
    sublinear_tf=True,    # apply log normalization
    min_df=3,             # ignore very rare terms
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ── Train Logistic Regression ─────────────────────────────────────────────────
print("Training Logistic Regression classifier...")
model = LogisticRegression(
    max_iter=1000,
    C=5.0,
    solver='lbfgs',
    random_state=42
)
model.fit(X_train_vec, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
print("\n========== Model Evaluation ==========")
y_pred = model.predict(X_test_vec)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)

print(f"  Accuracy  : {acc*100:.2f}%")
print(f"  Precision : {prec*100:.2f}%")
print(f"  Recall    : {rec*100:.2f}%")
print(f"  F1-Score  : {f1*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# ── Save Artifacts ────────────────────────────────────────────────────────────
print("Saving model and vectorizer...")
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(model, f)
with open(VEC_PATH, 'wb') as f:
    pickle.dump(vectorizer, f)

print(f"  Saved → {MODEL_PATH}")
print(f"  Saved → {VEC_PATH}")
print("\nTraining complete!")
