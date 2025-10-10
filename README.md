# App Review Sentiment Analysis for Play Store Apps

## Project Overview
This project analyzes Google Play Store app reviews using natural language processing and machine learning techniques to extract insights about user sentiment, identify common themes in reviews, and cluster similar feedback. The analysis helps app developers understand user feedback and prioritize improvements.

## Features
- **Sentiment Analysis**: Classifies reviews as positive, negative, or neutral using VADER sentiment analysis
- **TF-IDF Vectorization**: Converts text reviews into numerical features for analysis
- **K-Means Clustering**: Groups similar reviews to identify common themes and patterns
- **Interactive Dashboard**: Visualizes insights with filtering capabilities by category, sentiment, and clusters

## Visualizations
- Word clouds showing important terms in reviews
- Scatter plots of clustered reviews
- Sentiment distribution across app categories
- Average ratings by category
- Installs vs. ratings analysis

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
This project is licensed under the MIT License - see the LICENSE file for details.

## Author
- Dipesh Nawani