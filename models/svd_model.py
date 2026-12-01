import numpy as np
from scipy.sparse.linalg import svds

from utils.matrix_creation import center, user_means


class SVDModel:

    def __init__(self, k=20):
        self.k = k

    def fit(self, R):
        self.means = user_means(R)

        n_factors = min(
            self.k,
            min(R.shape) - 1,
        )

        # Center ratings using user means
        centered_matrix = center(R, self.means)

        # Perform truncated Singular Value Decomposition
        U, s, Vt = svds(
            centered_matrix,
            k=n_factors,
            random_state=42,
        )

        # Sort singular values in descending order
        order = np.argsort(s)[::-1]

        self.U = U[:, order]
        self.s = s[order]
        self.Vt = Vt[order, :]

        return self

    # Predict ratings for all users and movies
    def predict_matrix(self):
        predictions = (
            (self.U * self.s) @ self.Vt
            + self.means[:, None]
        )

        return np.clip(
            predictions,
            1,
            5,
        ).astype(np.float32)

    # Predict ratings for all movies for one user
    def predict_user(self, u):
        predictions = (
            (self.U[u] * self.s) @ self.Vt
            + self.means[u]
        )

        return np.clip(
            predictions,
            1,
            5,
        )

    # Predict ratings for specific user-movie pairs
    def predict_pairs(self, u, i):
        raw_predictions = np.einsum(
            "nk,kn->n",
            self.U[u] * self.s,
            self.Vt[:, i],
        )

        predictions = raw_predictions + self.means[u]

        return np.clip(
            predictions,
            1,
            5,
        )