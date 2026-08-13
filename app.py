import streamlit as st
import pandas as pd
import ast
import os
import requests

from dotenv import load_dotenv
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Recommendation System")
st.write("Select a movie and get 5 similar movie recommendations.")


# ==========================================
# CHECK API KEY
# ==========================================

if not TMDB_API_KEY:
    st.warning("TMDB API key not found. Check your .env file.")


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    movies = pd.merge(
        movies,
        credits,
        on="title"
    )

    movies = movies[
        [
            "movie_id",
            "title",
            "overview",
            "genres",
            "keywords",
            "cast",
            "crew"
        ]
    ]

    movies["overview"] = movies["overview"].fillna("")

    return movies


movies = load_data()


# ==========================================
# CONVERT GENRES & KEYWORDS
# ==========================================

def convert(text):

    try:
        L = []

        for item in ast.literal_eval(text):
            L.append(item["name"])

        return L

    except:
        return []


movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)


# ==========================================
# TOP 3 CAST
# ==========================================

def convert3(text):

    try:

        if isinstance(text, list):
            return text[:3]

        L = []

        for i, item in enumerate(ast.literal_eval(text)):

            if i < 3:
                L.append(item["name"])

        return L

    except:
        return []


movies["cast"] = movies["cast"].apply(convert3)


# ==========================================
# DIRECTOR
# ==========================================

def fetch_director(text):

    try:

        if isinstance(text, list):
            return text

        L = []

        for item in ast.literal_eval(text):

            if item["job"] == "Director":
                L.append(item["name"])

        return L

    except:
        return []


movies["crew"] = movies["crew"].apply(fetch_director)


# ==========================================
# CREATE TAGS
# ==========================================

movies["tags"] = (
    movies["overview"] + " " +
    movies["genres"].apply(lambda x: " ".join(x)) + " " +
    movies["keywords"].apply(lambda x: " ".join(x)) + " " +
    movies["cast"].apply(lambda x: " ".join(x)) + " " +
    movies["crew"].apply(lambda x: " ".join(x))
)


# ==========================================
# VECTORIZATION
# ==========================================

cv = CountVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = cv.fit_transform(
    movies["tags"]
).toarray()


# ==========================================
# COSINE SIMILARITY
# ==========================================

similarity = cosine_similarity(vectors)


# ==========================================
# RECOMMENDATION FUNCTION
# ==========================================

def recommend(movie):

    movie_index = movies[
        movies["title"] == movie
    ].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for i in movie_list:

        movie_data = movies.iloc[i[0]]

        recommendations.append({
            "title": movie_data["title"],
            "movie_id": movie_data["movie_id"]
        })

    return recommendations


# ==========================================
# TMDB API - GET MOVIE DETAILS
# ==========================================

@st.cache_data
def get_movie_details(movie_id):

    if not TMDB_API_KEY:
        st.error("TMDB API key not found.")
        return None

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"

    params = {
        "api_key": TMDB_API_KEY,
        "language": "en-US"
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        # Debug information
        if response.status_code != 200:
            st.error(
                f"TMDB API Error: {response.status_code} - "
                f"{response.text}"
            )
            return None

        return response.json()

    except requests.exceptions.RequestException as e:

        st.error(f"TMDB Connection Error: {e}")

        return None
# ==========================================
# MOVIE SELECTION
# ==========================================

movie = st.selectbox(
    "🎥 Select a movie",
    movies["title"].values
)


# ==========================================
# RECOMMEND BUTTON
# ==========================================

if st.button("🚀 Recommend Movies"):

    recommendations = recommend(movie)

    st.subheader("🎬 Recommended Movies")

    # Create 5 columns
    columns = st.columns(5)

    for index, recommendation in enumerate(recommendations):

        movie_title = recommendation["title"]
        movie_id = recommendation["movie_id"]

        movie_details = get_movie_details(movie_id)

        with columns[index]:

            # ==================================
            # POSTER
            # ==================================

            if movie_details:

                poster_path = movie_details.get(
                    "poster_path"
                )

                if poster_path:

                    poster_url = (
                        "https://image.tmdb.org/t/p/w500"
                        + poster_path
                    )

                    st.image(
                        poster_url,
                        use_container_width=True
                    )

                else:

                    st.write("🎬 No poster available")

                # ==============================
                # TITLE
                # ==============================

                st.markdown(
                    f"### {index + 1}. {movie_title}"
                )

                # ==============================
                # RATING
                # ==============================

                rating = movie_details.get(
                    "vote_average"
                )

                if rating is not None:

                    st.write(
                        f"⭐ Rating: {rating:.1f}/10"
                    )

                # ==============================
                # RELEASE DATE
                # ==============================

                release_date = movie_details.get(
                    "release_date"
                )

                if release_date:

                    st.write(
                        f"📅 {release_date}"
                    )

            else:

                st.markdown(
                    f"### {index + 1}. {movie_title}"
                )

                st.write(
                    "API Key Loaded:", bool(TMDB_API_KEY)
                )