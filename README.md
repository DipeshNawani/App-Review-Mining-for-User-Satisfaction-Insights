# 📱 App Review Mining for User Satisfaction Insights

### Sentiment Analysis · TF-IDF · K-Means Clustering · Interactive BI Dashboard for Google Play Store Reviews

**Tech:** Python · Streamlit · scikit-learn · NLTK (VADER) · Plotly · Pandas · NumPy · Matplotlib · WordCloud

> Turns unstructured Google Play Store reviews into actionable business intelligence by classifying sentiment, clustering similar feedback and presenting the insights in an interactive dashboard for app developers.

---

## 📑 Table of Contents
- [Project at a Glance](#-project-at-a-glance)
- [Highlights](#-highlights)
- [Architecture](#-architecture)
- [Data Flow](#-data-flow)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Getting Started](#-getting-started)
- [Dashboard](#-dashboard)
- [Results](#-results)
- [Key Learnings](#-key-learnings)
- [Future Work](#-future-work)
- [License](#-license)
- [Author](#-author)

---

## 📌 Project at a Glance

| | |
| :--- | :--- |
| **Role** | Developer & Author, Dipesh Nawani |
| **Problem** | App developers receive thousands of free-text reviews that are impossible to read manually, which makes it hard to see what users like, what frustrates them and what to fix first. |
| **Solution** | An NLP pipeline that cleans reviews, scores sentiment with **VADER**, converts text to **TF-IDF** features, groups similar feedback with **K-Means**, and surfaces everything in a filterable **Streamlit BI dashboard**. |
| **Scale** | ~64K user reviews across 1,074 apps, joined with metadata for ~10.8K Play Store listings |
| **Interface** | Streamlit dashboards (`bi_dashboard.py` is the full version) |

---

## ✨ Highlights

- 🎯 **Sentiment Analysis Engine**: classifies reviews as positive, negative or neutral using VADER.
- 🧮 **Feature Engineering Pipeline**: converts text to numerical features with TF-IDF (unigrams + bigrams).
- 🧩 **Clustering Framework**: groups similar reviews with K-Means to reveal common themes and patterns.
- 📊 **Interactive BI Dashboard**: filter by app category, sentiment and cluster.
- 🎨 **Polished Streamlit UX**: tabbed navigation, rich metrics and themed charts built for app developers.

---

## 🏗️ Architecture

```text
+--------------+     +----------------+     +----------------+     +------------------+
|  App Data    |     |  Preprocessing |     |   Sentiment    |     |    Clustering    |
|  Reviews +   | --> |  & Text        | --> |   Analysis     | --> |    Engine        |
|  Metadata    |     |  Cleaning      |     |   (VADER)      |     | (TF-IDF+K-Means) |
+--------------+     +----------------+     +----------------+     +--------+---------+
                                                                            |
                                                                            v
                                                                  +------------------+
                                                                  |  Streamlit BI    |
                                                                  |  Dashboard       |
                                                                  +------------------+
```

---

## 🔄 Data Flow

| Step | Stage | Description |
| :---: | :--- | :--- |
| 1 | **Data Ingestion** | Load app metadata and reviews from CSV files |
| 2 | **Preprocessing** | Lowercase, strip non-alphabetic characters, remove stopwords, lemmatize |
| 3 | **Sentiment Analysis** | Score each review with VADER (compound ≥ 0.05 → positive, ≤ −0.05 → negative, otherwise neutral) |
| 4 | **Feature Engineering** | TF-IDF vectors: up to 5,000 features, unigrams + bigrams, `min_df=5`, `max_df=0.9` |
| 5 | **Clustering** | Group similar reviews with K-Means (default `k = 4`) |
| 6 | **Visualization** | Present insights through the interactive dashboard |

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend / UI** | Streamlit, Plotly, Matplotlib, Seaborn |
| **Data Processing** | Pandas, NumPy, SciPy, NLTK |
| **NLP** | VADER Sentiment (NLTK), WordNet Lemmatizer, TF-IDF Vectorization |
| **Machine Learning** | Scikit-learn (K-Means, PCA) |
| **Visualization** | Matplotlib, WordCloud, Plotly |

---

## 📁 Project Structure

```text
App-Review-Mining-for-User-Satisfaction-Insights/
│
├── data/
│   ├── googleplaystore.csv                # App metadata (category, rating, installs, ...)
│   ├── googleplaystore_user_reviews.csv   # Raw user reviews
│   └── reviews_processed.csv              # Reviews with sentiment + cluster (dashboard input)
│
├── notebooks/                             # Exploration & preprocessing notebooks
├── sentiment_analysis.py                  # Cleaning, VADER sentiment, TF-IDF feature extraction
├── cluster_reviews.py                     # K-Means clustering on TF-IDF features
├── app.py                                 # Basic Streamlit dashboard
├── bi_dashboard.py                        # Enhanced BI dashboard with interactive filters
├── generate_tfidf_wordcloud.py            # Word clouds from TF-IDF features
├── generate_kmeans_visualization.py       # Cluster scatter plots
├── load_explore.py                        # Quick data exploration helper
├── X_tfidf.npz, tfidf_features.txt        # Saved TF-IDF matrix and vocabulary
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🗂️ Dataset

The project uses the Google Play Store datasets:

| File | Description |
| :--- | :--- |
| `googleplaystore.csv` | App metadata: category, rating, size, installs, type, last updated, versions |
| `googleplaystore_user_reviews.csv` | User reviews and their text |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.x
- Packages listed in `requirements.txt`

### Installation
```bash
git clone https://github.com/DipeshNawani/App-Review-Mining-for-User-Satisfaction-Insights.git
cd App-Review-Mining-for-User-Satisfaction-Insights

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Quick Start: Launch the Dashboard
Processed data is already included in `data/`, so you can open the dashboard right away:
```bash
streamlit run bi_dashboard.py
```

### Re-running the Full Pipeline
```bash
# 1. Clean text, run VADER sentiment, build TF-IDF features
python sentiment_analysis.py

# 2. Cluster reviews with K-Means (writes data/reviews_processed.csv)
python cluster_reviews.py

# 3. Generate visualizations
python generate_tfidf_wordcloud.py
python generate_kmeans_visualization.py
```
> **Note:** some scripts default to a local `D:\app-review-mining\` working directory for intermediate files. `cluster_reviews.py` accepts `--tfidf`, `--terms` and `--reviews` arguments; update the paths in `sentiment_analysis.py` to match your machine.

---

## 🖥️ Dashboard

**`bi_dashboard.py`** (full BI dashboard)
- **Sidebar filters**: app category, review sentiment and review cluster
- **Average rating by category**
- **Sentiment distribution** (donut chart)
- **Installs vs. ratings** correlation
- **Top words by sentiment**: separate Positive / Negative / Neutral tabs
- **App-specific analysis**: pick an app to see its details and sentiment breakdown
- **Sample reviews** in Positive / Negative / Neutral tabs

**`app.py`** (basic dashboard): app selector, app details, sentiment chart, top words in negative reviews and sample negative reviews.

### Key Visualizations

| Visualization | Purpose |
| :--- | :--- |
| **Word Clouds** | Important terms in positive and negative reviews |
| **Cluster Scatter Plots** | Visual grouping of similar reviews |
| **Sentiment Distribution** | Breakdown by app category |
| **Rating Analysis** | Average ratings by category |
| **Business Metrics** | Installs vs. ratings correlation |

---

## 📊 Results

Analysis of **64,295 reviews across 1,074 apps**:

| Sentiment | Reviews | Share |
| :--- | ---: | ---: |
| Positive | 25,838 | 40.2% |
| Neutral | 31,184 | 48.5% |
| Negative | 7,273 | 11.3% |

| Cluster (K-Means, k = 4) | Reviews | Observation |
| :---: | ---: | :--- |
| 0 | 63,002 | Dominant general-feedback cluster containing nearly all negative reviews |
| 1 | 606 | Small, almost entirely positive cluster |
| 2 | 685 | Small, almost entirely positive cluster |
| 3 | 2 | Outlier cluster |

**Outcomes**
- Identified key factors influencing user sentiment
- Discovered clusters of similar feedback to help prioritize improvements
- Built interactive visualizations for exploring app review data

> **Notes:** reviews with missing text are cleaned to an empty string, which VADER scores as neutral, so the neutral share includes them. The K-Means result is highly imbalanced at `k = 4`; tuning `k` or moving to topic modeling is a natural next step.

---

## 🧠 Key Learnings

- **End-to-end NLP workflow:** raw reviews → cleaning → sentiment → vectorization → clustering → dashboard, with each stage saved as a reusable artifact (`X_tfidf.npz`, `tfidf_features.txt`, processed CSV).
- **Lexicon vs. learned sentiment:** VADER gives fast, label-free sentiment scoring, but missing or very short text collapses to neutral and needs explicit handling.
- **Clustering needs tuning:** K-Means on sparse TF-IDF vectors can produce one dominant cluster, so the choice of `k` and the feature space matter as much as the algorithm.
- **Dashboards make analysis usable:** sidebar filters over category, sentiment and cluster turn static analysis into something a developer can explore.

---

## 🗺️ Future Work

- Implement topic modeling for more detailed theme extraction
- Add time-series analysis to track sentiment changes over time
- Integrate with app development workflows for continuous feedback analysis

---

## 📜 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Dipesh Nawani**
🔗 GitHub: https://github.com/DipeshNawani
