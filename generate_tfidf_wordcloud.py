import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from scipy import sparse
import os

# Load the TF-IDF matrix and feature names
X_tfidf = sparse.load_npz('X_tfidf.npz')
with open('tfidf_features.txt', 'r') as f:
    feature_names = f.read().splitlines()

# Calculate the average TF-IDF score for each term across all documents
tfidf_means = X_tfidf.mean(axis=0).tolist()[0]

# Create a dictionary of terms and their average TF-IDF scores
tfidf_dict = {feature_names[i]: tfidf_means[i] for i in range(len(feature_names))}

# Filter out terms with very low scores
filtered_dict = {k: v for k, v in tfidf_dict.items() if v > 0.01}

# Create and generate the word cloud
plt.figure(figsize=(12, 8))
wordcloud = WordCloud(
    width=1200, 
    height=800,
    background_color='white',
    max_words=100,
    colormap='viridis',
    random_state=42
).generate_from_frequencies(filtered_dict)

# Display the word cloud
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('TF-IDF Feature Importance Word Cloud', fontsize=20)
plt.tight_layout()

# Save the word cloud as an image
output_path = 'tfidf_wordcloud.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Word cloud saved as {output_path}")

# Also create a bar chart of top terms
top_n = 20
top_terms = sorted(filtered_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
terms = [term for term, _ in top_terms]
scores = [score for _, score in top_terms]

plt.figure(figsize=(12, 8))
plt.barh(range(len(terms)), scores, align='center')
plt.yticks(range(len(terms)), terms)
plt.xlabel('Average TF-IDF Score')
plt.title(f'Top {top_n} TF-IDF Terms')
plt.tight_layout()

# Save the bar chart
bar_output_path = 'tfidf_top_terms.png'
plt.savefig(bar_output_path, dpi=300, bbox_inches='tight')
print(f"Bar chart saved as {bar_output_path}")