import json

import numpy as np

from utils.matrix_creation import row_index


# Calculate dot products between user and movie latent factors
def pair_dot(U, V, rows, cols, chunk=200_000):
    predictions = np.empty(len(rows))

    for start in range(0, len(rows), chunk):
        section = slice(start, start + chunk)

        predictions[section] = np.einsum(
            "ij,ij->i",
            U[rows[section]],
            V[cols[section]],
        )

    return predictions


# Update latent factors using Alternating Least Squares
def als_step(indptr, indices, data, factors, lam):
    n_factors = factors.shape[1]

    identity = np.eye(n_factors)

    updated_factors = np.zeros(
        (len(indptr) - 1, n_factors)
    )

    for row in range(len(indptr) - 1):
        start = indptr[row]
        end = indptr[row + 1]

        if start == end:
            continue

        observed_factors = factors[indices[start:end]]

        regularized_gram = (
            observed_factors.T @ observed_factors
            + lam * (end - start) * identity
        )

        updated_factors[row] = np.linalg.solve(
            regularized_gram,
            observed_factors.T @ data[start:end],
        )

    return updated_factors


class PMFModel:

    # Initialize model parameters
    def __init__(
        self,
        k=30,
        lam=0.1,
        n_iter=40,
        patience=3,
        bias_reg=(10.0, 15.0),
        seed=42,
    ):
        self.k = k
        self.lam = lam
        self.n_iter = n_iter
        self.patience = patience
        self.bias_reg = bias_reg
        self.seed = seed

        self.history = {
            "train_mse": [],
            "val_mse": [],
        }

        self.best_iter = n_iter

    # Calculate global, user, and movie biases
    def _fit_baseline(self, R):
        rows = row_index(R)
        cols = R.indices
        ratings = R.data

        n_users, n_items = R.shape

        self.mu = float(ratings.mean())

        item_counts = np.bincount(
            cols,
            minlength=n_items,
        )

        item_sums = np.bincount(
            cols,
            weights=ratings - self.mu,
            minlength=n_items,
        )

        self.bi = item_sums / (
            item_counts + self.bias_reg[0]
        )

        user_counts = np.bincount(
            rows,
            minlength=n_users,
        )

        residuals = (
            ratings
            - self.mu
            - self.bi[cols]
        )

        user_sums = np.bincount(
            rows,
            weights=residuals,
            minlength=n_users,
        )

        self.bu = user_sums / (
            user_counts + self.bias_reg[1]
        )

        return rows, cols

    # Predict ratings for specific user-movie pairs
    def predict_pairs(self, u, i):
        raw_predictions = (
            self.mu
            + self.bu[u]
            + self.bi[i]
            + pair_dot(self.U, self.V, u, i)
        )

        return np.clip(raw_predictions, 1, 5)

    # Predict ratings for all movies for one user
    def predict_user(self, u):
        raw_predictions = (
            self.mu
            + self.bu[u]
            + self.bi
            + self.V @ self.U[u]
        )

        return np.clip(raw_predictions, 1, 5)

    # Predict ratings for selected users and all movies
    def predict_rows(self, idx):
        raw_predictions = (
            self.mu
            + self.bu[idx, None]
            + self.bi[None, :]
            + self.U[idx] @ self.V.T
        )

        return np.clip(raw_predictions, 1, 5)

    # Generate the complete predicted rating matrix
    def predict_matrix(self):
        user_indices = np.arange(self.U.shape[0])

        return self.predict_rows(user_indices).astype(
            np.float32
        )

    # Train the PMF model using Alternating Least Squares
    def fit(self, R, val=None):
        R = R.tocsr()

        rows, cols = self._fit_baseline(R)

        residuals = R.copy().astype(float)

        residuals.data = (
            R.data
            - self.mu
            - self.bu[rows]
            - self.bi[cols]
        )

        residuals_t = residuals.T.tocsr()

        rng = np.random.RandomState(self.seed)

        self.U = np.zeros(
            (R.shape[0], self.k)
        )

        self.V = rng.normal(
            0,
            0.1,
            (R.shape[1], self.k),
        )

        self.history = {
            "train_mse": [],
            "val_mse": [],
        }

        if val is not None and len(val[2]) == 0:
            val = None

        best_val = np.inf
        best_state = None
        stale = 0

        for iteration in range(1, self.n_iter + 1):

            # Update user latent factors
            self.U = als_step(
                residuals.indptr,
                residuals.indices,
                residuals.data,
                self.V,
                self.lam,
            )

            # Update movie latent factors
            self.V = als_step(
                residuals_t.indptr,
                residuals_t.indices,
                residuals_t.data,
                self.U,
                self.lam,
            )

            # Calculate training MSE
            train_errors = (
                self.predict_pairs(rows, cols) - R.data
            )

            train_mse = float(
                np.mean(train_errors ** 2)
            )

            self.history["train_mse"].append(train_mse)

            if val is None:
                continue

            # Calculate validation MSE
            val_users, val_items, val_ratings = val

            val_predictions = self.predict_pairs(
                val_users,
                val_items,
            )

            val_mse = float(
                np.mean((val_predictions - val_ratings) ** 2)
            )

            self.history["val_mse"].append(val_mse)

            # Save the best model and apply early stopping
            if val_mse < best_val - 1e-5:
                best_val = val_mse

                best_state = (
                    self.U.copy(),
                    self.V.copy(),
                )

                stale = 0
                self.best_iter = iteration

            else:
                stale += 1

                if stale >= self.patience:
                    break

        # Restore the best latent factors
        if best_state is not None:
            self.U, self.V = best_state

        return self

    # Save trained model parameters
    def save(self, directory):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(directory / "U.npy", self.U)
        np.save(directory / "V.npy", self.V)
        np.save(directory / "bu.npy", self.bu)
        np.save(directory / "bi.npy", self.bi)
        np.save(directory / "mu.npy", np.array(self.mu))

        (directory / "params.json").write_text(
            json.dumps(
                {
                    "k": self.k,
                    "lam": self.lam,
                    "n_iter": self.n_iter,
                    "patience": self.patience,
                    "bias_reg": list(self.bias_reg),
                    "seed": self.seed,
                }
            )
        )

    # Load a previously trained model
    @classmethod
    def load(cls, directory):
        params = json.loads(
            (directory / "params.json").read_text()
        )

        params["bias_reg"] = tuple(params["bias_reg"])

        model = cls(**params)

        model.U = np.load(directory / "U.npy")
        model.V = np.load(directory / "V.npy")
        model.bu = np.load(directory / "bu.npy")
        model.bi = np.load(directory / "bi.npy")
        model.mu = float(
            np.load(directory / "mu.npy")
        )

        return model