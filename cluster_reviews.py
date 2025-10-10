import os
import argparse
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans

def load_tfidf(npz_path, features_path):
    X = sparse.load_npz(npz_path)
    with open(features_path, 'r', encoding='utf-8') as f:
        terms = [line.strip() for line in f]
    return X, terms

def run_kmeans(X, terms, n_clusters=4, topn=10, random_state=42):
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    sizes = pd.Series(labels).value_counts().sort_index()
    print(f"\nKMeans n_clusters={n_clusters} — cluster sizes:")
    print(sizes.to_string())

    order_centroids = km.cluster_centers_.argsort()[:, ::-1]
    print("\nTop terms per cluster:")
    for i in range(n_clusters):
        top_terms = [terms[ind] for ind in order_centroids[i, :topn] if ind < len(terms)]
        print(f"Cluster {i}:", top_terms)

    return labels

def main():
    parser = argparse.ArgumentParser(description="Cluster reviews with KMeans and save processed CSV")
    parser.add_argument("--tfidf", default=r"D:\app-review-mining\X_tfidf.npz", help="path to X_tfidf.npz")
    parser.add_argument("--terms", default=r"D:\app-review-mining\tfidf_features.txt", help="path to tfidf_features.txt")
    parser.add_argument("--reviews", default=r"D:\app-review-mining\sentiment_results.csv", help="path to reviews CSV (with cleaned_review, sentiment, etc.)")
    parser.add_argument("--n_clusters", type=int, default=4, help="number of clusters")
    parser.add_argument("--out", default=os.path.join("data", "reviews_processed.csv"), help="output CSV (ready for dashboard)")
    args = parser.parse_args()

    if not os.path.exists(args.tfidf) or not os.path.exists(args.terms):
        raise SystemExit("Missing X_tfidf.npz or tfidf_features.txt — run sentiment_analysis.py first.")

    print("Loading TF-IDF matrix and feature names...")
    X, terms = load_tfidf(args.tfidf, args.terms)
    print("Loading reviews CSV...")
    reviews = pd.read_csv(args.reviews)

    labels = run_kmeans(X, terms, n_clusters=args.n_clusters)
    reviews['cluster'] = labels

    # Keep a compact set of useful columns for dashboard; if missing, keep available ones
    keep_cols = ['App', 'Translated_Review', 'cleaned_review', 'sent_score', 'sentiment', 'cluster']
    cols_to_save = [c for c in keep_cols if c in reviews.columns]
    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    reviews.to_csv(out_path, index=False, columns=cols_to_save)
    print(f"\nSaved processed reviews for dashboard to: {out_path}")

if __name__ == "__main__":
    main()