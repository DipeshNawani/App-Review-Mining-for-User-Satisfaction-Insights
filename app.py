import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

# Load data
df = pd.read_csv('data/reviews_processed.csv')
# Load app metadata
apps_metadata = pd.read_csv('data/googleplaystore.csv')

# Debug: Show column names
# st.write("CSV Columns:", df.columns.tolist())

# Set correct column names based on your CSV
REVIEW_COL = 'Translated_Review'
CLEAN_COL = 'cleaned_review'

# App title
st.title("App Review Mining - Dashboard")

# App selection filter
app_choice = st.selectbox('Choose app', df['App'].unique())

# Filter data for selected app
df_app = df[df['App'] == app_choice]

# Get app metadata
app_info = apps_metadata[apps_metadata['App'] == app_choice].iloc[0] if not apps_metadata[apps_metadata['App'] == app_choice].empty else None

# Display app details
st.subheader("App Details")
if app_info is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Category:**", app_info.get('Category', 'N/A'))
        st.write("**Rating:**", app_info.get('Rating', 'N/A'))
        st.write("**Size:**", app_info.get('Size', 'N/A'))
        st.write("**Installs:**", app_info.get('Installs', 'N/A'))
    with col2:
        st.write("**Type:**", app_info.get('Type', 'N/A'))
        st.write("**Last Updated:**", app_info.get('Last Updated', 'N/A'))
        st.write("**Current Version:**", app_info.get('Current Ver', 'N/A'))
        st.write("**Android Version:**", app_info.get('Android Ver', 'N/A'))
else:
    st.write("No detailed information available for this app.")

# Show total reviews and sentiment distribution
st.subheader("Sentiment Analysis")
st.write("Total reviews:", len(df_app))
st.bar_chart(df_app['sentiment'].value_counts())

# Sentiment trend by version (if AppVersion exists — it's not in your current CSV)
if 'AppVersion' in df_app.columns:
    ver_sent = df_app.groupby(['AppVersion','sentiment']).size().unstack(fill_value=0)
    st.line_chart(ver_sent)

# Top words in negative reviews
neg_text = " ".join(df_app[df_app['sentiment']=='negative'][CLEAN_COL].astype(str).tolist())
most_common = Counter(neg_text.split()).most_common(20)
st.write("Top words in negative reviews:", most_common)

# Show sample negative reviews
st.subheader("Sample negative reviews")
for r in df_app[df_app['sentiment']=='negative'][REVIEW_COL].head(5):
    st.write("-", r)
