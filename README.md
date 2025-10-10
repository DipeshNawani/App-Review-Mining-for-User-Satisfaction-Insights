# App Review Sentiment Analysis for Play Store Apps

## About
The App Review Sentiment Analysis project is a comprehensive solution designed to help app developers gain valuable insights from user reviews on the Google Play Store. By leveraging advanced NLP and machine learning techniques, this tool transforms unstructured text reviews into actionable business intelligence, enabling developers to make data-driven decisions for app improvement.

## Project Overview
This project analyzes Google Play Store app reviews using natural language processing and machine learning techniques to extract insights about user sentiment, identify common themes in reviews, and cluster similar feedback. The analysis helps app developers understand user feedback and prioritize improvements.

## Highlights
- **Sentiment Analysis Engine** – Classifies reviews as positive, negative, or neutral using VADER sentiment analysis
- **Feature Engineering Pipeline** – Converts text reviews into numerical features using TF-IDF vectorization
- **Clustering Framework** – Groups similar reviews with K-Means to identify common themes and patterns
- **Interactive BI Dashboard** – Visualizes insights with filtering capabilities by category, sentiment, and clusters
- **Polished Streamlit UX** – Tabbed navigation, rich metrics, and themed dashboards for app developers

## Architecture
```
┌──────────┐      ┌────────────┐      ┌─────────────┐      ┌───────────────┐
│ App Data │  →   │ Sentiment  │  →   │ Clustering  │  →   │ Streamlit UI  │
│ Reviews  │      │  Analysis  │      │  Engine     │      │  Dashboard    │
│ Metadata │      └────────────┘      └─────────────┘      └───────────────┘
```

## Technology Stack
| Layer | Technologies |
|-------|--------------|
| Frontend / UI | Streamlit, Matplotlib, Plotly |
| Data Processing | Pandas, NumPy, NLTK |
| NLP | VADER Sentiment, TF-IDF Vectorization |
| Machine Learning | Scikit-learn (K-Means, PCA) |
| Visualization | Matplotlib, Wordcloud, Plotly |

## Data Flow
1. **Data Ingestion** - Load app metadata and reviews from CSV files
2. **Preprocessing** - Clean text, remove stopwords, and normalize data
3. **Sentiment Analysis** - Apply VADER to classify review sentiment
4. **Feature Engineering** - Convert text to TF-IDF vectors
5. **Clustering** - Group similar reviews using K-Means
6. **Visualization** - Present insights through interactive dashboard

## Key Visualizations
- **Word Clouds** - Important terms in positive/negative reviews
- **Cluster Scatter Plots** - Similar review groupings
- **Sentiment Distribution** - Breakdown by app category
- **Rating Analysis** - Average ratings by category
- **Business Metrics** - Installs vs. ratings correlation

## Project Structure
- `sentiment_analysis.py`: Performs sentiment analysis on app reviews
- `cluster_reviews.py`: Implements K-means clustering on review data
- `app.py`: Streamlit dashboard for basic visualization
- `bi_dashboard.py`: Enhanced BI-style dashboard with interactive filters
- `generate_tfidf_wordcloud.py`: Creates word cloud visualizations from TF-IDF features
- `generate_kmeans_visualization.py`: Generates cluster visualizations

## Dataset
The project uses Google Play Store datasets:
- `googleplaystore.csv`: Contains app metadata (category, rating, installs, etc.)
- `googleplaystore_user_reviews.csv`: Contains user reviews and ratings

## Getting Started

### Prerequisites
- Python 3.x
- Required packages listed in `requirements.txt`

### Installation
1. Clone the repository
   ```
   git clone https://github.com/DipeshNawani/App-Review-Sentiment-Analysis-for-Play-Store-Apps.git
   ```
2. Install dependencies
   ```
   pip install -r requirements.txt
   ```

### Running the Analysis
1. Run sentiment analysis
   ```
   python sentiment_analysis.py
   ```
2. Run clustering
   ```
   python cluster_reviews.py
   ```
3. Generate visualizations
   ```
   python generate_tfidf_wordcloud.py
   python generate_kmeans_visualization.py
   ```

### Launching the Dashboard
```
streamlit run bi_dashboard.py
```

## Results
- Identified key factors influencing user sentiment
- Discovered clusters of similar feedback to prioritize improvements
- Created interactive visualizations for exploring app review data

## Future Work
- Implement topic modeling for more detailed theme extraction
- Add time-series analysis to track sentiment changes over time
- Integrate with app development workflows for continuous feedback analysis

## License
This project is licensed under the MIT License - see the [MIT License](https://opensource.org/licenses/MIT) for details.

## Author
- Dipesh Nawani