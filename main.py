import pandas as pd
import ast

# ==========================================
# 1. LOAD DATASETS
# ==========================================

movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")


# ==========================================
# 2. MERGE DATASETS
# ==========================================

movies = pd.merge(movies, credits, on="title")


# ==========================================
# 3. SELECT REQUIRED COLUMNS
# ==========================================

movies = movies[
    [
        'movie_id',
        'title',
        'overview',
        'genres',
        'keywords',
        'cast',
        'crew'
    ]
]


# ==========================================
# 4. HANDLE MISSING VALUES
# ==========================================

movies['overview'] = movies['overview'].fillna('')


# ==========================================
# 5. CONVERT GENRES AND KEYWORDS
# ==========================================

def convert(text):
    L = []

    for i in ast.literal_eval(text):
        L.append(i['name'])

    return L


movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)


# ==========================================
# 6. GET TOP 3 CAST MEMBERS
# ==========================================

def convert3(text):
    L = []

    for i, item in enumerate(ast.literal_eval(text)):
        if i < 3:
            L.append(item['name'])

    return L


movies['cast'] = movies['cast'].apply(convert3)


# ==========================================
# 7. GET DIRECTOR
# ==========================================

def fetch_director(text):
    L = []

    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            L.append(i['name'])

    return L


movies['crew'] = movies['crew'].apply(fetch_director)


# ==========================================
# 8. CREATE TAGS
# ==========================================

movies['tags'] = (
    movies['overview'] + ' ' +
    movies['genres'].apply(lambda x: ' '.join(x)) + ' ' +
    movies['keywords'].apply(lambda x: ' '.join(x)) + ' ' +
    movies['cast'].apply(lambda x: ' '.join(x)) + ' ' +
    movies['crew'].apply(lambda x: ' '.join(x))
)


# ==========================================
# 9. DISPLAY DATA
# ==========================================

print(movies[['title', 'tags']].head())


# ==========================================
# 10. COUNT VECTORIZER
# ==========================================

from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(
    max_features=5000,
    stop_words='english'
)

vectors = cv.fit_transform(movies['tags']).toarray()

print("Vector Shape:", vectors.shape)


# ==========================================
# 11. COSINE SIMILARITY
# ==========================================

from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(vectors)

print("Similarity Shape:", similarity.shape)


# ==========================================
# 12. RECOMMENDATION FUNCTION
# ==========================================

def recommend(movie):

    # Find movie index
    movie_index = movies[movies['title'] == movie].index[0]

    # Get similarity scores
    distances = similarity[movie_index]

    # Sort movies according to similarity
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print("\nRecommended Movies:")

    for i in movie_list:
        print(movies.iloc[i[0]].title)


# ==========================================
# 13. TEST RECOMMENDATION
# ==========================================

movie_name = input("Enter movie name: ")

recommend(movie_name)