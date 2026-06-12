import pandas as pd
import difflib
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, request, render_template

import gdown

ratings_url = "https://drive.google.com/file/d/1fEe-9M4opEjtjcUUVQvhsEraFPmaXJOj/view?usp=sharing"

movies_url = "https://drive.google.com/file/d/1nrgkf6mr2CnDyAzT1QBMFcgRwIr9KsV4/view?usp=sharing"
# Download files from Google Drive
gdown.download(movies_url, "movies.csv", quiet=False)
gdown.download(ratings_url, "ratings.csv", quiet=False)
# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")


# Merge ratings and movies on movieId
movie_data = pd.merge(ratings, movies, on='movieId')

# Filter before pivot to avoid huge matrix
top_movies = movie_data['title'].value_counts().head(100).index
top_users = movie_data['userId'].value_counts().head(100).index
filtered_data = movie_data[movie_data['title'].isin(top_movies) & movie_data['userId'].isin(top_users)]

# Now safe to pivot
user_movie_matrix = filtered_data.pivot_table(index='userId', columns='title', values='rating').fillna(0)

# Cosine similarity
item_similarity = cosine_similarity(user_movie_matrix.T)
item_similarity_df = pd.DataFrame(item_similarity, index=user_movie_matrix.columns, columns=user_movie_matrix.columns)

# Recommendation function with fuzzy match
def recommend(title):
    title = title.strip().lower()
    all_titles = item_similarity_df.columns.tolist()
    close_matches = difflib.get_close_matches(title, [t.lower() for t in all_titles], n=1, cutoff=0.6)
    
    if not close_matches:
        return ["Movie not found in dataset."]
    
    matched_title = next((t for t in all_titles if t.lower() == close_matches[0]), None)
    if matched_title is None:
        return ["Movie not found in dataset."]
    
    sim_scores = item_similarity_df[matched_title].sort_values(ascending=False)[1:6]
    return sim_scores.index.tolist()

# Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend_movie():
    movie = request.form['movie']
    recommendations = recommend(movie)
    return render_template('result.html', movie=movie, recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)
