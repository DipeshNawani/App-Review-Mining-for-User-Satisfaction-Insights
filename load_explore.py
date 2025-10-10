import pandas as pd

apps = pd.read_csv('data/googleplaystore.csv')      # App metadata
reviews = pd.read_csv('data/googleplaystore_user_reviews.csv')  # User reviews

print("Apps dataset shape:", apps.shape)
print("Reviews dataset shape:", reviews.shape)

print("\nApps sample:")
print(apps.head())

print("\nReviews sample:")
print(reviews.head())