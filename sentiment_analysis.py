import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
import os
from scipy import sparse

# ...existing code...
# Download required nltk data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('vader_lexicon')

# Load datasets
try:
    reviews = pd.read_csv("data/googleplaystore_user_reviews.csv")
    print("✅ User reviews dataset loaded successfully!")
except FileNotFoundError:
    print("❌ File not found. Make sure 'googleplaystore_user_reviews.csv' is in D:\\app-review-mining\\")
    exit()

print("\nColumns available:", list(reviews.columns))
print("Total rows:", len(reviews))

# Basic cleaning function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if isinstance(text, str):
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        words = text.split()
        words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
        return ' '.join(words)
    return ""

# Clean the Translated_Review column
if 'Translated_Review' in reviews.columns:
    reviews['cleaned_review'] = reviews['Translated_Review'].apply(clean_text)
else:
    print("❌ Column 'Translated_Review' not found! Check the dataset.")
    exit()

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Compute sentiment scores
reviews['sent_score'] = reviews['cleaned_review'].apply(lambda x: sia.polarity_scores(x)['compound'])

# Label based on score
def label_sent(score):
    if score >= 0.05:
        return 'positive'
    elif score <= -0.05:
        return 'negative'
    else:
        return 'neutral'

reviews['sentiment'] = reviews['sent_score'].apply(label_sent)

# Quick sentiment counts
print("\nSentiment counts:")
print(reviews['sentiment'].value_counts())

# Save results
reviews.to_csv(r"D:\app-review-mining\sentiment_results.csv", index=False)
print("\n✅ Sentiment analysis completed and saved as 'sentiment_results.csv'!")

# ==== Robust TF-IDF feature extraction ====
possible_cols = [
    'cleaned_review',
    'Translated_Review', 'Translated_review', 'translated_review',
    'clean_review', 'review', 'content'
]
text_col = next((c for c in possible_cols if c in reviews.columns), None)

if text_col is None:
    raise SystemExit("❌ No text column found for TF-IDF. Expected one of: " + ", ".join(possible_cols))

docs = reviews[text_col].fillna('').astype(str)
non_empty = docs.str.strip().astype(bool).sum()
print(f"Using column '{text_col}' for TF-IDF (non-empty docs: {non_empty})")

if non_empty == 0:
    raise SystemExit("❌ The selected text column contains no non-empty documents. Check your data or column selection.")

vectorizer = TfidfVectorizer(max_df=0.9, min_df=5, max_features=5000, ngram_range=(1,2))
try:
    X_tfidf = vectorizer.fit_transform(docs)
except ValueError as e:
    raise SystemExit(f"TF-IDF failed: {e}. Try reducing min_df or ensuring the text column contains tokens.")

# Quick checks
print("TF-IDF matrix shape:", X_tfidf.shape)
print("Sample feature count:", len(vectorizer.get_feature_names_out()))

# Save sparse matrix + feature names for later use
sparse.save_npz(r"D:\app-review-mining\X_tfidf.npz", X_tfidf)
with open(r"D:\app-review-mining\tfidf_features.txt", 'w', encoding='utf-8') as f:
    for feat in vectorizer.get_feature_names_out():
        f.write(feat + '\n')