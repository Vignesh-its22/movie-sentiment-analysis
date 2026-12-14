"""
app.py
======
Flask REST API for Movie Review Sentiment Analysis.

Endpoints:
  GET  /            → serves the frontend index.html
  POST /predict     → { "review": "..." } → { "sentiment", "confidence", "label" }
  GET  /health      → { "status": "ok" }

Run:
  python app.py
  
Then open: http://127.0.0.1:5000
"""

import os
import re
import pickle
import nltk

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── Download NLTK data ────────────────────────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, '..', 'frontend')
MODEL_PATH   = os.path.join(BASE_DIR, 'model.pkl')
VEC_PATH     = os.path.join(BASE_DIR, 'vectorizer.pkl')

# ── Load Model & Vectorizer ───────────────────────────────────────────────────
print("Loading model and vectorizer...")
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(VEC_PATH, 'rb') as f:
    vectorizer = pickle.load(f)
print("  Ready.")

# ── Preprocessing (must match train_model.py exactly) ─────────────────────────
stemmer    = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)   # allow requests from frontend during dev

# Serve frontend
@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)

# Health check
@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)

    review = data.get('review', '').strip()
    if not review:
        return jsonify({'error': 'Please provide a review text.'}), 400

    if len(review) < 10:
        return jsonify({'error': 'Review is too short. Please write at least a sentence.'}), 400

    # Preprocess → vectorize → predict
    cleaned    = preprocess(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    proba      = model.predict_proba(vectorized)[0]

    sentiment   = 'positive' if prediction == 1 else 'negative'
    confidence  = float(max(proba)) * 100   # percentage

    # N-gram insights: top contributing bigrams/unigrams
    feature_names  = vectorizer.get_feature_names_out()
    coef           = model.coef_[0]
    tokens_in_review = cleaned.split()
    
    # Build bigrams from the cleaned review
    bigrams = [f"{tokens_in_review[i]} {tokens_in_review[i+1]}"
               for i in range(len(tokens_in_review) - 1)]
    all_terms = tokens_in_review + bigrams

    term_scores = []
    feat_index  = {f: i for i, f in enumerate(feature_names)}
    for term in all_terms:
        if term in feat_index:
            score = coef[feat_index[term]]
            term_scores.append({'term': term, 'score': float(score)})

    # Top 5 positive and negative signal words
    term_scores.sort(key=lambda x: x['score'], reverse=True)
    top_positive = [t['term'] for t in term_scores if t['score'] > 0][:5]
    top_negative = [t['term'] for t in term_scores if t['score'] < 0][:5]

    return jsonify({
        'sentiment'    : sentiment,
        'label'        : 'Positive 😊' if sentiment == 'positive' else 'Negative 😞',
        'confidence'   : round(confidence, 2),
        'top_positive' : top_positive,
        'top_negative' : top_negative,
        'word_count'   : len(review.split())
    })

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
