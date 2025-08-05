import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict

def preprocess_data(data_df, image_features_df, all_items):
    # Merge review and image features
    df = pd.merge(data_df, image_features_df, on='asin', how='left')
    
    # Fill missing text with empty string, image features with neutral value
    text_cols = ['clean_review', 'clean_description', 'title']
    image_cols = ['image_feature_0', 'image_feature_1', 'image_feature_2']
    df[text_cols] = df[text_cols].fillna('')
    df[image_cols] = df[image_cols].fillna(0.5)
    
    # Fit TF-IDF on combined textual input
    all_text = df['clean_review'] + " " + df['clean_description'] + " " + df['title'] + df['primary_category']
    text_vectorizer = TfidfVectorizer(max_features=128)
    text_vectorizer.fit(all_text)

    # Build user-item interaction matrix
    user_item_matrix = defaultdict(list)
    for _, row in df.iterrows():
        user_item_matrix[row['reviewerID']].append(row['asin'])

    # Build item feature dictionary
    item_features = {}
    for _, row in df.iterrows():
        asin = row['asin']
        if asin not in item_features:
            # Static text features from title + description + category
            static_text = text_vectorizer.transform([
                row['title'] + " " + row['clean_description'] + " " + row['primary_category']
            ]).toarray().flatten()

            # Static image features
            image_vec = np.array([row['image_feature_0'], row['image_feature_1'], row['image_feature_2']])

            # Interaction text: average of reviews for this item
            item_reviews = df[df['asin'] == asin]['clean_review']
            interaction_text = text_vectorizer.transform(item_reviews).toarray().mean(axis=0) if not item_reviews.empty else np.zeros(128)

            # Interaction rating: mean rating for this item
            avg_rating = df[df['asin'] == asin]['overall'].mean()
            avg_rating = avg_rating if not pd.isna(avg_rating) else 3.0  # fallback

            item_features[asin] = {
                'static_text': static_text,
                'static_image': image_vec,
                'interaction_text': interaction_text,
                'interaction_rating': avg_rating,
                'overall': row['overall'],
                'sentiment': row['sentiment']
            }

    # Index mappings
    user_to_idx = {user: i for i, user in enumerate(user_item_matrix)}
    item_to_idx = {item: i for i, item in enumerate(all_items)}

    return user_to_idx, item_to_idx, user_item_matrix, item_features
