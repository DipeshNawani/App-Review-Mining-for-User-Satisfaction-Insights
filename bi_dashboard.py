import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="App Review Mining - BI Dashboard",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for a more BI-like appearance
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .metric-card {
        background-color: white;
        border-radius: 5px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        padding: 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #3498db;
    }
    .metric-label {
        font-size: 14px;
        color: #7f8c8d;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    reviews = pd.read_csv('data/reviews_processed.csv')
    apps = pd.read_csv('data/googleplaystore.csv')
    
    # Clean installs column for numeric analysis
    if 'Installs' in apps.columns:
        # Handle non-numeric values like 'Free'
        apps['Installs_Numeric'] = apps['Installs'].str.replace('[+,]', '', regex=True)
        # Convert to numeric, errors='coerce' will set invalid values to NaN
        apps['Installs_Numeric'] = pd.to_numeric(apps['Installs_Numeric'], errors='coerce')
        # Fill NaN values with 0
        apps['Installs_Numeric'] = apps['Installs_Numeric'].fillna(0)
    
    return reviews, apps

reviews_df, apps_df = load_data()

# Set correct column names based on your CSV
REVIEW_COL = 'Translated_Review'
CLEAN_COL = 'cleaned_review'

# Dashboard title
st.title("📱 App Review Mining - BI Dashboard")
st.markdown("### Comprehensive Analysis of Google Play Store Apps and Reviews")

# Sidebar filters
st.sidebar.header("Filters")

# Category filter
categories = ['All Categories'] + sorted(apps_df['Category'].unique().tolist())
selected_category = st.sidebar.selectbox('App Category', categories)

# Sentiment filter
sentiments = ['All Sentiments'] + sorted(reviews_df['sentiment'].unique().tolist())
selected_sentiment = st.sidebar.selectbox('Review Sentiment', sentiments)

# Cluster filter (if available)
if 'cluster' in reviews_df.columns:
    clusters = ['All Clusters'] + sorted(reviews_df['cluster'].unique().astype(str).tolist())
    selected_cluster = st.sidebar.selectbox('Review Cluster', clusters)
else:
    selected_cluster = 'All Clusters'

# Apply filters
filtered_apps = apps_df
if selected_category != 'All Categories':
    filtered_apps = filtered_apps[filtered_apps['Category'] == selected_category]

filtered_reviews = reviews_df
if selected_sentiment != 'All Sentiments':
    filtered_reviews = filtered_reviews[filtered_reviews['sentiment'] == selected_sentiment]
if selected_cluster != 'All Clusters' and 'cluster' in reviews_df.columns:
    filtered_reviews = filtered_reviews[filtered_reviews['cluster'].astype(str) == selected_cluster]

# Merge filtered data
merged_data = filtered_reviews.merge(filtered_apps, on='App', how='inner')

# Dashboard metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-value">{len(filtered_apps)}</div>', unsafe_allow_html=True)
    st.markdown('<div class="metric-label">Total Apps</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-value">{len(filtered_reviews)}</div>', unsafe_allow_html=True)
    st.markdown('<div class="metric-label">Total Reviews</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    avg_rating = filtered_apps['Rating'].mean()
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-value">{avg_rating:.2f}</div>', unsafe_allow_html=True)
    st.markdown('<div class="metric-label">Average Rating</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    positive_pct = (filtered_reviews['sentiment'] == 'positive').mean() * 100
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-value">{positive_pct:.1f}%</div>', unsafe_allow_html=True)
    st.markdown('<div class="metric-label">Positive Sentiment</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# Main dashboard visualizations
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Average Rating by Category")
    
    # Bar chart: Average rating per category
    category_ratings = apps_df.groupby('Category')['Rating'].mean().sort_values(ascending=False)
    fig = px.bar(
        category_ratings.reset_index(),
        x='Category',
        y='Rating',
        color='Rating',
        color_continuous_scale='viridis',
        title='Average Rating by App Category'
    )
    fig.update_layout(xaxis_tickangle=-45, height=500)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🍩 Sentiment Distribution")
    
    # Pie chart: Sentiment distribution
    sentiment_counts = reviews_df['sentiment'].value_counts()
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title='Review Sentiment Distribution',
        color_discrete_sequence=px.colors.qualitative.Set3,
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Installs vs Ratings")
    
    # Line chart: Installs vs Ratings
    # Group by rating rounded to nearest 0.1
    apps_df['Rating_Rounded'] = apps_df['Rating'].round(1)
    if 'Installs_Numeric' in apps_df.columns:
        installs_by_rating = apps_df.groupby('Rating_Rounded')['Installs_Numeric'].mean().reset_index()
        installs_by_rating = installs_by_rating.sort_values('Rating_Rounded')
        
        fig = px.line(
            installs_by_rating,
            x='Rating_Rounded',
            y='Installs_Numeric',
            markers=True,
            title='Average Installs by App Rating',
            labels={'Rating_Rounded': 'App Rating', 'Installs_Numeric': 'Average Installs'}
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("Installs data not available in numeric format")

with col2:
    st.subheader("🔍 Top Words by Sentiment")
    
    # Create tabs for different sentiments
    sentiment_tabs = st.tabs(["Positive", "Negative", "Neutral"])
    
    with sentiment_tabs[0]:
        pos_text = " ".join(reviews_df[reviews_df['sentiment'] == 'positive'][CLEAN_COL].astype(str).tolist())
        pos_common = Counter(pos_text.split()).most_common(15)
        pos_df = pd.DataFrame(pos_common, columns=['Word', 'Count'])
        
        fig = px.bar(
            pos_df,
            x='Count',
            y='Word',
            orientation='h',
            color='Count',
            title='Top Words in Positive Reviews',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with sentiment_tabs[1]:
        neg_text = " ".join(reviews_df[reviews_df['sentiment'] == 'negative'][CLEAN_COL].astype(str).tolist())
        neg_common = Counter(neg_text.split()).most_common(15)
        neg_df = pd.DataFrame(neg_common, columns=['Word', 'Count'])
        
        fig = px.bar(
            neg_df,
            x='Count',
            y='Word',
            orientation='h',
            color='Count',
            title='Top Words in Negative Reviews',
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with sentiment_tabs[2]:
        if 'neutral' in reviews_df['sentiment'].unique():
            neu_text = " ".join(reviews_df[reviews_df['sentiment'] == 'neutral'][CLEAN_COL].astype(str).tolist())
            neu_common = Counter(neu_text.split()).most_common(15)
            neu_df = pd.DataFrame(neu_common, columns=['Word', 'Count'])
            
            fig = px.bar(
                neu_df,
                x='Count',
                y='Word',
                orientation='h',
                color='Count',
                title='Top Words in Neutral Reviews',
                color_continuous_scale='Blues'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No neutral sentiment data available")

st.markdown("---")

# App selection for detailed view
st.subheader("📱 App-Specific Analysis")
app_choice = st.selectbox('Choose an app for detailed analysis', filtered_apps['App'].unique())

# Filter data for selected app
app_reviews = reviews_df[reviews_df['App'] == app_choice]
app_info = apps_df[apps_df['App'] == app_choice].iloc[0] if not apps_df[apps_df['App'] == app_choice].empty else None

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"App Details: {app_choice}")
    if app_info is not None:
        st.markdown(f"""
        **Category:** {app_info.get('Category', 'N/A')}  
        **Rating:** {app_info.get('Rating', 'N/A')}  
        **Size:** {app_info.get('Size', 'N/A')}  
        **Installs:** {app_info.get('Installs', 'N/A')}  
        **Type:** {app_info.get('Type', 'N/A')}  
        **Last Updated:** {app_info.get('Last Updated', 'N/A')}  
        **Current Version:** {app_info.get('Current Ver', 'N/A')}  
        **Android Version:** {app_info.get('Android Ver', 'N/A')}
        """)
    else:
        st.write("No detailed information available for this app.")

with col2:
    st.subheader("Sentiment Distribution")
    app_sentiment = app_reviews['sentiment'].value_counts()
    fig = px.pie(
        values=app_sentiment.values,
        names=app_sentiment.index,
        title=f'Sentiment Distribution for {app_choice}',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig, use_container_width=True)

# Sample reviews
st.subheader("Sample Reviews")
review_tabs = st.tabs(["Positive Reviews", "Negative Reviews", "Neutral Reviews"])

with review_tabs[0]:
    pos_reviews = app_reviews[app_reviews['sentiment'] == 'positive'][REVIEW_COL].head(5).tolist()
    if pos_reviews:
        for i, review in enumerate(pos_reviews, 1):
            st.markdown(f"**Review {i}:** {review}")
    else:
        st.write("No positive reviews available for this app.")

with review_tabs[1]:
    neg_reviews = app_reviews[app_reviews['sentiment'] == 'negative'][REVIEW_COL].head(5).tolist()
    if neg_reviews:
        for i, review in enumerate(neg_reviews, 1):
            st.markdown(f"**Review {i}:** {review}")
    else:
        st.write("No negative reviews available for this app.")

with review_tabs[2]:
    if 'neutral' in app_reviews['sentiment'].unique():
        neu_reviews = app_reviews[app_reviews['sentiment'] == 'neutral'][REVIEW_COL].head(5).tolist()
        if neu_reviews:
            for i, review in enumerate(neu_reviews, 1):
                st.markdown(f"**Review {i}:** {review}")
        else:
            st.write("No neutral reviews available for this app.")
    else:
        st.write("No neutral sentiment data available for this app.")

# Footer
st.markdown("---")
st.markdown("### App Review Mining Project - BI Dashboard")
st.markdown("This dashboard provides comprehensive insights into app reviews and metadata from the Google Play Store.")