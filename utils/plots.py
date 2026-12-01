
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "SVD": "#4C72B0",
    "PMF": "#DD8452",
}


def save_fig(fig, path):
    """Save a figure and release its memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_pmf_convergence(history, best_iter):
    """Plot PMF training and validation MSE across iterations."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    steps = np.arange(1, len(history["train_mse"]) + 1)

    ax.plot(
        steps,
        history["train_mse"],
        label="Train MSE",
        color=COLORS["SVD"],
    )

    if history["val_mse"]:
        val_steps = np.arange(1, len(history["val_mse"]) + 1)

        ax.plot(
            val_steps,
            history["val_mse"],
            label="Validation MSE",
            color=COLORS["PMF"],
        )

    ax.axvline(
        best_iter,
        ls="--",
        color="grey",
        label=f"Selected iteration ({best_iter})",
    )

    ax.set_title("PMF convergence: MSE vs. iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean squared error")
    ax.legend()
    ax.grid(alpha=0.3)

    return fig


def plot_rmse_comparison(scores):
    """Compare the test RMSE obtained by SVD and PMF."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    names = list(scores)

    bars = ax.bar(
        names,
        [scores[name] for name in names],
        color=[COLORS[name] for name in names],
    )

    for bar, name in zip(bars, names):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            scores[name] + 0.005,
            f"{scores[name]:.4f}",
            ha="center",
        )

    ax.set_title("Test RMSE by model")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_ylim(0, max(scores.values()) * 1.15)

    return fig


def plot_predicted_vs_actual(actual, predictions, n=5000, seed=42):
    """Visualize predicted ratings against actual ratings."""
    rng = np.random.RandomState(seed)
    actual = np.asarray(actual)

    idx = rng.choice(
        len(actual),
        min(n, len(actual)),
        replace=False,
    )

    fig, axes = plt.subplots(
        1,
        len(predictions),
        figsize=(5.5 * len(predictions), 5),
    )

    for ax, (name, pred) in zip(
        np.atleast_1d(axes),
        predictions.items(),
    ):
        jitter = rng.uniform(-0.15, 0.15, len(idx))

        ax.scatter(
            actual[idx] + jitter,
            np.asarray(pred)[idx],
            s=6,
            alpha=0.3,
            color=COLORS[name],
        )

        ax.plot(
            [1, 5],
            [1, 5],
            "k--",
            lw=1,
        )

        ax.set_title(f"{name}: predicted vs. actual ratings")
        ax.set_xlabel("Actual rating")
        ax.set_ylabel("Predicted rating")
        ax.set_xlim(0.5, 5.5)
        ax.set_ylim(0.5, 5.5)
        ax.grid(alpha=0.3)

    return fig


def plot_user_comparison(user_id, frame):
    """Compare SVD and PMF predictions for one user."""
    frame = frame.sort_values("PMF")
    pos = np.arange(len(frame))

    fig, ax = plt.subplots(
        figsize=(9, 0.5 * len(frame) + 2)
    )

    ax.barh(
        pos - 0.2,
        frame["SVD"],
        height=0.4,
        label="SVD",
        color=COLORS["SVD"],
    )

    ax.barh(
        pos + 0.2,
        frame["PMF"],
        height=0.4,
        label="PMF",
        color=COLORS["PMF"],
    )

    ax.set_yticks(pos)
    ax.set_yticklabels(
        [title[:45] for title in frame["title"]]
    )

    ax.set_title(
        f"User {user_id}: SVD vs. PMF predicted ratings"
    )
    ax.set_xlabel("Predicted rating")
    ax.set_ylabel("Recommended movie")
    ax.set_xlim(0, 5.2)
    ax.legend(loc="lower right")

    return fig


def plot_top_recommendations(counts):
    """Display the movies most frequently recommended by PMF."""
    fig, ax = plt.subplots(figsize=(9, 6))

    data = counts.sort_values("count")

    ax.barh(
        [title[:45] for title in data["title"]],
        data["count"],
        color=COLORS["PMF"],
    )

    ax.set_title(
        "Most frequently recommended movies "
        "(PMF top-10, sampled users)"
    )
    ax.set_xlabel(
        "Number of users receiving the recommendation"
    )
    ax.set_ylabel("Movie")

    return fig
