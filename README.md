# 🎬 Movie Recommendation System

A Machine Learning based movie recommendation system that recommends 5 similar movies based on the selected movie.

## 🚀 Features

- Select a movie from the dataset
- Get 5 similar movie recommendations
- Content-based recommendation
- Cosine Similarity
- TMDB API integration
- Movie posters
- Movie ratings
- Release dates
- Streamlit web interface

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- TMDB API
- Requests
- python-dotenv

## 🧠 Machine Learning

The system uses:

- Movie Overview
- Genres
- Keywords
- Top 3 Cast Members
- Director

These features are combined using CountVectorizer and Cosine Similarity to find similar movies.

## 📂 Dataset

- tmdb_5000_movies.csv
- tmdb_5000_credits.csv

## ▶️ Run Locally

Install dependencies:

    pip install -r requirements.txt

Create a `.env` file:

    TMDB_API_KEY=your_api_key

Run the application:

    streamlit run app.py

## 🔐 Security

The TMDB API key is stored in `.env` and is not uploaded to GitHub.

## 👩‍💻 Author

**Anju Kumari**