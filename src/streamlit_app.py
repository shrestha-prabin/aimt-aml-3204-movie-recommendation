import os

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(layout="wide")
st.title("Movie Recommendation")

df = pd.read_csv(
    "data/u.data",
    sep="\t",
    header=None,
    names=["user_id", "item_id", "rating", "timestamp"],
)

n_users = df["user_id"].nunique()
n_movies = df["item_id"].nunique()

movie_df = pd.read_csv("data/movie_sentiment.csv")


class MatrixFactorization(nn.Module):
    def __init__(self, n_users, n_items, n_factors=50):
        super(MatrixFactorization, self).__init__()
        self.user_factors = nn.Embedding(n_users, n_factors)
        self.item_factors = nn.Embedding(n_items, n_factors)

    def forward(self, user, item):
        return (self.user_factors(user) * self.item_factors(item)).sum(1)


def recommend_movies(user_id, model, n=10, exclude=[]):
    user_id = torch.tensor([user_id])
    movie_ids = torch.arange(n_movies)
    user_ids = torch.tensor([user_id.item()] * n_movies)
    preds = model(user_ids, movie_ids)

    top_movies = torch.topk(preds, len(preds)).indices

    # Exclude movies that the user has watched
    top_movies = [movie.item() for movie in top_movies if movie.item() not in exclude]

    return top_movies[:n]


model = MatrixFactorization(n_users, n_movies)
model.load_state_dict(torch.load("models/collaborative_filtering_model.pth"))
model.eval()

selected_user_id = st.selectbox(
    "Select a user",
    sorted(df["user_id"].unique()),
)

st.subheader("User Top Movies")
user_movies_df = df[df["user_id"] == selected_user_id].sort_values(
    by="rating", ascending=False
)
user_top_movies = {
    movie["item_id"]: movie["rating"] for _, movie in user_movies_df.head(16).iterrows()
}

cols = st.columns(8)
for i, (movie_id, rating) in enumerate(user_top_movies.items()):
    movie_title = movie_df[movie_df["item_id"] == movie_id]["title"].values[0]
    image_path = f"data/images/{movie_id}.jpg"
    if not os.path.exists(image_path):
        image_path = "data/images/default.jpg"

    cols[i % 8].image(image_path, caption=f"{rating}★")


recommended_movies = recommend_movies(
    selected_user_id, model, 10, exclude=user_top_movies.keys()
)

st.subheader("Recommended")

cols = st.columns(5)
for i, movie_id in enumerate(recommended_movies):
    movie_title = movie_df[movie_df["item_id"] == movie_id]["title"].values[0]

    image_path = f"data/images/{movie_id}.jpg"
    if not os.path.exists(image_path):
        image_path = "data/images/default.jpg"

    cols[i % 5].image(image_path, caption=movie_title)
