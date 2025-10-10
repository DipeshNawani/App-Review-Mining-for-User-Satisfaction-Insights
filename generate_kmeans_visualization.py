import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os

# Load the TF-IDF matrix and feature names
print("Loading TF-IDF matrix...")
X_tfidf = sparse.load_npz('X_tfidf.npz')
with open('tfidf_features.txt', 'r') as f:
    feature_names = f.read().splitlines()

# Load the reviews data
print("Loading reviews data...")
reviews = pd.read_csv('sentiment_results.csv')

# Run K-Means clustering
print("Running K-Means clustering...")
n_clusters = 4
km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
labels = km.fit_predict(X_tfidf)

# Apply PCA to reduce dimensions for visualization
print("Applying PCA for dimensionality reduction...")
pca = PCA(n_components=2, random_state=42)
X_dense = X_tfidf.toarray()
X_pca = pca.fit_transform(X_dense)

# Create a DataFrame for plotting
plot_df = pd.DataFrame({
    'x': X_pca[:, 0],
    'y': X_pca[:, 1],
    'cluster': labels
})

# Extract app names if available
if 'App' in reviews.columns:
    plot_df['app'] = reviews['App'].values
else:
    plot_df['app'] = [f"Review_{i}" for i in range(len(plot_df))]

# Extract sentiment if available
if 'sentiment' in reviews.columns:
    plot_df['sentiment'] = reviews['sentiment'].values
else:
    plot_df['sentiment'] = 'unknown'

# Create a scatter plot of the clusters
plt.figure(figsize=(12, 10))

# Define colors for clusters
colors = ['#4285F4', '#EA4335', '#FBBC05', '#34A853', '#8F00FF', '#00FFFF', '#FF00FF', '#FF8000']
markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

# Plot each cluster with a different color
for i in range(n_clusters):
    cluster_data = plot_df[plot_df['cluster'] == i]
    plt.scatter(
        cluster_data['x'], 
        cluster_data['y'],
        s=50, 
        c=colors[i % len(colors)],
        marker=markers[i % len(markers)],
        alpha=0.7,
        label=f'Cluster {i}'
    )

# Add cluster centroids
centroids_pca = pca.transform(km.cluster_centers_)
plt.scatter(
    centroids_pca[:, 0], 
    centroids_pca[:, 1],
    s=200, 
    c='black',
    marker='X',
    alpha=1,
    label='Centroids'
)

# Get top terms for each cluster to use as annotations
order_centroids = km.cluster_centers_.argsort()[:, ::-1]
top_terms = {}
for i in range(n_clusters):
    top_terms[i] = [feature_names[ind] for ind in order_centroids[i, :5] if ind < len(feature_names)]

# Add annotations for cluster meanings
for i, (x, y) in enumerate(centroids_pca):
    terms = ", ".join(top_terms[i][:3])  # Show top 3 terms
    plt.annotate(
        f"Cluster {i}:\n{terms}",
        (x, y),
        textcoords="offset points",
        xytext=(0, 10),
        ha='center',
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8)
    )

# Add title and labels
plt.title('K-Means Clustering of App Reviews (PCA Visualization)', fontsize=16)
plt.xlabel('Principal Component 1', fontsize=12)
plt.ylabel('Principal Component 2', fontsize=12)
plt.legend(title="Clusters", title_fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

# Improve layout
plt.tight_layout()

# Save the visualization
output_path = 'kmeans_clusters.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Cluster visualization saved as {output_path}")

# Create a second visualization showing sentiment distribution by cluster
plt.figure(figsize=(12, 8))

# Count sentiments by cluster
sentiment_counts = pd.crosstab(plot_df['cluster'], plot_df['sentiment'])
sentiment_counts_pct = sentiment_counts.div(sentiment_counts.sum(axis=1), axis=0) * 100

# Plot stacked bar chart
sentiment_counts_pct.plot(
    kind='bar', 
    stacked=True, 
    colormap='viridis',
    figsize=(12, 8)
)

plt.title('Sentiment Distribution by Cluster', fontsize=16)
plt.xlabel('Cluster', fontsize=12)
plt.ylabel('Percentage', fontsize=12)
plt.xticks(rotation=0)
plt.legend(title="Sentiment")
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add cluster descriptions
for i in range(n_clusters):
    terms = ", ".join(top_terms[i][:3])
    plt.annotate(
        f"Top terms: {terms}",
        xy=(i, 105),
        ha='center',
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8)
    )

plt.tight_layout()

# Save the sentiment distribution visualization
sentiment_output_path = 'kmeans_sentiment_distribution.png'
plt.savefig(sentiment_output_path, dpi=300, bbox_inches='tight')
print(f"Sentiment distribution visualization saved as {sentiment_output_path}")