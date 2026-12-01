from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from models.pmf_model import PMFModel
from utils.data_loader import (
    ROOT,
    build_index,
    encode,
    load_movies,
    load_ratings,
    split_ratings,
)
from utils.matrix_creation import to_csr


REPORTS_DIR = ROOT / "reports"
MODEL_NAMES = ("svd", "pmf")


# Store datasets, indexes, and trained models in one context.
@dataclass(eq=False)
class Context:
    ratings: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame

    user_ids: np.ndarray
    movie_ids: np.ndarray

    user_lookup: dict
    movie_lookup: dict

    titles: np.ndarray
    genres: np.ndarray

    seen: object
    item_counts: np.ndarray

    svd: np.ndarray
    pmf: PMFModel


# Load datasets and trained models once for reuse.
@lru_cache(maxsize=1)
def get_context():
    svd_path = REPORTS_DIR / "svd_predictions.npy"
    pmf_path = REPORTS_DIR / "pmf_factors"

    if not svd_path.exists() or not pmf_path.exists():
        raise FileNotFoundError(
            "Trained models not found. Run `python train.py` first."
        )

    ratings = load_ratings()
    movies = load_movies().set_index("movie_id")

    user_ids, movie_ids = build_index(ratings)
    ratings = encode(ratings, user_ids, movie_ids)

    train, test = split_ratings(ratings)

    seen = to_csr(
        ratings,
        len(user_ids),
        len(movie_ids),
    )

    user_lookup = {
        int(user_id): index
        for index, user_id in enumerate(user_ids)
    }

    movie_lookup = {
        int(movie_id): index
        for index, movie_id in enumerate(movie_ids)
    }

    titles = (
        movies["title"]
        .reindex(movie_ids)
        .fillna("Unknown")
        .values
    )

    genres = (
        movies["genres"]
        .reindex(movie_ids)
        .fillna("")
        .values
    )

    item_counts = np.diff(seen.tocsc().indptr)

    svd_predictions = np.load(
        svd_path,
        mmap_mode="r",
    )

    pmf_model = PMFModel.load(pmf_path)

    return Context(
        ratings=ratings,
        train=train,
        test=test,
        user_ids=user_ids,
        movie_ids=movie_ids,
        user_lookup=user_lookup,
        movie_lookup=movie_lookup,
        titles=titles,
        genres=genres,
        seen=seen,
        item_counts=item_counts,
        svd=svd_predictions,
        pmf=pmf_model,
    )


# Convert a real user ID into its internal matrix index.
def user_index(ctx, user_id):
    try:
        user_id = int(user_id)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid user id: {user_id!r}"
        ) from None

    if user_id not in ctx.user_lookup:
        raise ValueError(f"Unknown user id: {user_id}")

    return ctx.user_lookup[user_id]


# Get predicted ratings from the selected model.
def user_scores(ctx, u, model):
    if hasattr(model, "predict_user"):
        return np.asarray(
            model.predict_user(u),
            dtype=float,
        )

    if model == "svd":
        return np.asarray(ctx.svd[u], dtype=float)

    if model == "pmf":
        return ctx.pmf.predict_user(u)

    raise ValueError(f"Unknown model: {model!r}")


# Generate recommendations while excluding movies already rated by the user.
def generate_recommendations(user_id, model, top_n=10):
    ctx = get_context()

    u = user_index(ctx, user_id)
    scores = user_scores(ctx, u, model).copy()

    scores[ctx.seen[u].indices] = -np.inf

    top_indices = np.argsort(-scores)[:top_n]

    return pd.DataFrame({
        "rank": np.arange(1, len(top_indices) + 1),
        "movie_id": ctx.movie_ids[top_indices],
        "title": ctx.titles[top_indices],
        "genres": ctx.genres[top_indices],
        "predicted_rating": scores[top_indices].round(3),
    })


# Return the highest-rated movies for a selected user.
def user_top_rated(user_id, n=10):
    ctx = get_context()

    u = user_index(ctx, user_id)

    user_ratings = ctx.ratings[
        ctx.ratings["u"] == u
    ]

    user_ratings = user_ratings.sort_values(
        ["rating", "timestamp"],
        ascending=False,
    ).head(n)

    movie_indices = user_ratings["i"].values

    return pd.DataFrame({
        "movie_id": user_ratings["movie_id"].values,
        "title": ctx.titles[movie_indices],
        "genres": ctx.genres[movie_indices],
        "rating": user_ratings["rating"].values,
    })


# Save recommendations from both models in one CSV file.
def save_user_recommendations(user_id, top_n=10):
    frames = []

    for model_name in MODEL_NAMES:
        recommendations = generate_recommendations(
            user_id,
            model_name,
            top_n,
        )

        recommendations.insert(
            0,
            "model",
            model_name.upper(),
        )

        frames.append(recommendations)

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        REPORTS_DIR
        / f"user_{int(user_id)}_recommendations.csv"
    )

    result.to_csv(
        output_path,
        index=False,
    )

    return result


# Compare SVD and PMF scores for movies recommended by either model.
def compare_models(user_id, top_n=10):
    ctx = get_context()

    u = user_index(ctx, user_id)

    svd_scores = user_scores(ctx, u, "svd")
    pmf_scores = user_scores(ctx, u, "pmf")

    recommended_movies = set()

    for model_name in MODEL_NAMES:
        recommendations = generate_recommendations(
            user_id,
            model_name,
            top_n,
        )

        recommended_movies.update(
            recommendations["movie_id"].tolist()
        )

    movie_indices = np.array([
        ctx.movie_lookup[movie_id]
        for movie_id in recommended_movies
    ])

    return pd.DataFrame({
        "title": ctx.titles[movie_indices],
        "SVD": svd_scores[movie_indices],
        "PMF": pmf_scores[movie_indices],
    })


# Summarize important PMF latent factors using popular movies and genres.
@lru_cache(maxsize=1)
def factor_summary(ctx, top=3, min_ratings=100):
    V = ctx.pmf.V
    U = ctx.pmf.U

    popular_mask = ctx.item_counts >= min_ratings

    if popular_mask.sum() < 20:
        fallback_count = min(200, len(V))

        popular_mask = (
            ctx.item_counts
            >= np.sort(ctx.item_counts)[-fallback_count]
        )

    popular_indices = np.where(popular_mask)[0]

    genre_matrix = pd.Series(
        ctx.genres[popular_indices]
    ).str.get_dummies("|")

    importance = (
        np.linalg.norm(U, axis=0)
        * np.linalg.norm(V, axis=0)
    )

    rows = []

    for factor_index in np.argsort(-importance):
        factor_loadings = V[popular_indices, factor_index]

        loading_order = np.argsort(factor_loadings)

        genre_loadings = (
            genre_matrix.T.values @ factor_loadings
            / np.maximum(genre_matrix.sum().values, 1)
        )

        genre_names = genre_matrix.columns.values

        positive_movies = popular_indices[
            loading_order[::-1][:top]
        ]

        negative_movies = popular_indices[
            loading_order[:top]
        ]

        rows.append({
            "factor": int(factor_index),

            "importance_pct": round(
                100 * importance[factor_index] / importance.sum(),
                2,
            ),

            "positive_pole": "; ".join(
                ctx.titles[positive_movies]
            ),

            "negative_pole": "; ".join(
                ctx.titles[negative_movies]
            ),

            "genre_positive": genre_names[
                np.argmax(genre_loadings)
            ],

            "genre_negative": genre_names[
                np.argmin(genre_loadings)
            ],
        })

    return pd.DataFrame(rows)


# Create readable labels for PMF latent factors.
def factor_labels(ctx):
    summary = factor_summary(ctx)

    return {
        int(row.factor): (
            f"F{int(row.factor)}: "
            f"{row.genre_positive} vs {row.genre_negative}"
        )
        for row in summary.itertuples()
    }


# Explain a predicted rating through its latent-factor contributions.
def explain_recommendation(user_id, movie_id, n_factors=5):
    ctx = get_context()

    u = user_index(ctx, user_id)

    movie_id = int(movie_id)

    if movie_id not in ctx.movie_lookup:
        raise ValueError(f"Unknown movie id: {movie_id}")

    i = ctx.movie_lookup[movie_id]

    pmf = ctx.pmf
    labels = factor_labels(ctx)

    contributions = pmf.U[u] * pmf.V[i]

    top_factors = np.argsort(
        -np.abs(contributions)
    )[:n_factors]

    baseline = (
        pmf.mu
        + pmf.bu[u]
        + pmf.bi[i]
    )

    latent_contribution = contributions.sum()

    predicted_rating = np.clip(
        baseline + latent_contribution,
        1,
        5,
    )

    return {
        "user_id": int(user_id),
        "movie_id": movie_id,
        "title": ctx.titles[i],

        "baseline": float(baseline),
        "latent": float(latent_contribution),
        "predicted": float(predicted_rating),

        "factors": [
            {
                "label": labels[int(factor_index)],
                "contribution": float(
                    contributions[factor_index]
                ),
            }
            for factor_index in top_factors
        ],
    }


# Count the most frequently recommended movies across sampled users.
def top_recommended_counts(
    model="pmf",
    n_users=500,
    top_n=10,
    n_show=15,
    seed=42,
):
    ctx = get_context()

    rng = np.random.RandomState(seed)

    sample_indices = np.sort(
        rng.choice(
            len(ctx.user_ids),
            min(n_users, len(ctx.user_ids)),
            replace=False,
        )
    )

    if model == "svd":
        scores = np.asarray(
            ctx.svd[sample_indices],
            dtype=float,
        )
    elif model == "pmf":
        scores = ctx.pmf.predict_rows(sample_indices)
    else:
        raise ValueError(f"Unknown model: {model!r}")

    seen_movies = ctx.seen[sample_indices].tocoo()

    scores[
        seen_movies.row,
        seen_movies.col,
    ] = -np.inf

    top_indices = np.argsort(
        -scores,
        axis=1,
    )[:, :top_n]

    recommendation_counts = np.bincount(
        top_indices.ravel(),
        minlength=len(ctx.movie_ids),
    )

    best_indices = np.argsort(
        -recommendation_counts
    )[:n_show]

    return pd.DataFrame({
        "title": ctx.titles[best_indices],
        "count": recommendation_counts[best_indices],
    })


# Calculate recommendation and prediction metrics for an individual user.
def user_report(user_id, top_n=10):
    ctx = get_context()

    u = user_index(ctx, user_id)

    train = ctx.train[ctx.train["u"] == u]
    test = ctx.test[ctx.test["u"] == u]

    # Calculate PMF predictions.
    pmf_train_predictions = ctx.pmf.predict_pairs(
        train["u"].values,
        train["i"].values,
    )

    pmf_test_predictions = ctx.pmf.predict_pairs(
        test["u"].values,
        test["i"].values,
    )

    # Calculate SVD predictions.
    svd_train_predictions = np.asarray(
        ctx.svd[
            train["u"].values,
            train["i"].values,
        ],
        dtype=float,
    )

    svd_test_predictions = np.asarray(
        ctx.svd[
            test["u"].values,
            test["i"].values,
        ],
        dtype=float,
    )

    # Calculate root mean squared error.
    def err(actual, predictions):
        if len(actual) == 0:
            return float("nan")

        return float(
            np.sqrt(
                np.mean((actual - predictions) ** 2)
            )
        )

    # Generate PMF recommendations excluding training movies.
    scores = ctx.pmf.predict_user(u).copy()

    scores[train["i"].values] = -np.inf

    top_indices = np.argsort(-scores)[:top_n]

    # Identify relevant movies in the test set.
    liked_movies = set(
        test.loc[
            test["rating"] >= 4,
            "i",
        ].tolist()
    )

    # Calculate the user's most common genre.
    genres = pd.Series(
        ctx.genres[train["i"].values]
    ).str.split("|").explode()

    genre_distribution = genres.value_counts(normalize=True)

    return {
        "user_id": int(user_id),

        "n_train": int(len(train)),
        "n_test": int(len(test)),

        "rating_std": float(train["rating"].std()),

        "top_genre_share": float(
            genre_distribution.iloc[0]
        ),

        "top_genre": str(
            genre_distribution.index[0]
        ),

        "pmf_rmse_train": err(
            train["rating"].values,
            pmf_train_predictions,
        ),

        "pmf_rmse_test": err(
            test["rating"].values,
            pmf_test_predictions,
        ),

        "svd_rmse_train": err(
            train["rating"].values,
            svd_train_predictions,
        ),

        "svd_rmse_test": err(
            test["rating"].values,
            svd_test_predictions,
        ),

        "pmf_precision_at_10": float(
            sum(
                1 for movie_index in top_indices
                if movie_index in liked_movies
            ) / top_n
        ),
    }