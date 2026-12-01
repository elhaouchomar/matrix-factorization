
import json

import numpy as np

from models.pmf_model import PMFModel
from models.svd_model import SVDModel
from utils import plots
from utils import recommendation as rec
from utils.data_loader import (
    RANDOM_STATE,
    ROOT,
    build_index,
    encode,
    load_ratings,
    split_ratings,
)
from utils.matrix_creation import (
    center,
    mae,
    rmse,
    save_normalized,
    to_csr,
    user_means,
)


REPORTS = ROOT / "reports"
PROCESSED = ROOT / "processed"

SVD_KS = (5, 10, 15, 20, 30, 50)

PMF_GRID = [
    (k, lam)
    for k in (20, 40)
    for lam in (0.05, 0.1, 0.2)
]


def select_svd(fit, val, shape):
    R_fit = to_csr(fit, *shape)
    curve = []

    for k in SVD_KS:
        model = SVDModel(k).fit(R_fit)

        train_predictions = model.predict_pairs(
            fit["u"].values,
            fit["i"].values,
        )

        val_predictions = model.predict_pairs(
            val["u"].values,
            val["i"].values,
        )

        train_rmse = rmse(
            fit["rating"],
            train_predictions,
        )

        val_rmse = rmse(
            val["rating"],
            val_predictions,
        )

        curve.append((k, train_rmse, val_rmse))

        print(
            f"SVD k={k}: train={train_rmse:.4f} "
            f"val={val_rmse:.4f}"
        )

    best_k = min(curve, key=lambda row: row[2])[0]

    return best_k, curve


def select_pmf(fit, val, shape):
    R_fit = to_csr(fit, *shape)

    val_data = (
        val["u"].values,
        val["i"].values,
        val["rating"].values,
    )

    best = None

    for k, lam in PMF_GRID:
        model = PMFModel(
            k=k,
            lam=lam,
            n_iter=30,
        ).fit(
            R_fit,
            val=val_data,
        )

        score = min(model.history["val_mse"])

        print(
            f"PMF k={k} lam={lam}: "
            f"val RMSE={np.sqrt(score):.4f} "
            f"best_iter={model.best_iter}"
        )

        if best is None or score < best[0]:
            best = (score, model, k, lam)

    return best[1], best[2], best[3]


def evaluate_models(svd, pmf, test):
    users = test["u"].values
    items = test["i"].values
    actual = test["rating"].values

    predictions = {
        "SVD": svd.predict_pairs(users, items),
        "PMF": pmf.predict_pairs(users, items),
    }

    scores = {
        name: rmse(actual, predicted)
        for name, predicted in predictions.items()
    }

    improvement = (
        100 * (scores["SVD"] - scores["PMF"])
        / scores["SVD"]
    )

    metrics = {
        "SVD_RMSE": round(scores["SVD"], 4),
        "PMF_RMSE": round(scores["PMF"], 4),
        "PMF_vs_SVD_improvement_%": round(improvement, 2),
    }

    extra_metrics = {
        "SVD_MAE": round(
            mae(actual, predictions["SVD"]),
            4,
        ),
        "PMF_MAE": round(
            mae(actual, predictions["PMF"]),
            4,
        ),
    }

    return (
        actual,
        predictions,
        scores,
        metrics,
        extra_metrics,
    )


def pick_users(test, n=3, min_test=40):
    counts = test.groupby("u").size()
    eligible = counts[counts >= min_test].index.values

    if len(eligible) < n:
        eligible = counts.nlargest(n).index.values

    rng = np.random.RandomState(RANDOM_STATE)

    return rng.choice(
        eligible,
        n,
        replace=False,
    )


def save_model_reports(
    metrics,
    extra_metrics,
    svd,
    pmf,
    actual,
    predictions,
    scores,
    pmf_selected,
):

    (REPORTS / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    (REPORTS / "extra_metrics.json").write_text(
        json.dumps(extra_metrics, indent=2),
        encoding="utf-8",
    )

    np.save(
        REPORTS / "svd_predictions.npy",
        svd.predict_matrix(),
    )

    pmf.save(REPORTS / "pmf_factors")

    plots.save_fig(
        plots.plot_pmf_convergence(
            pmf_selected.history,
            pmf_selected.best_iter,
        ),
        REPORTS / "pmf_convergence.png",
    )

    plots.save_fig(
        plots.plot_rmse_comparison(scores),
        REPORTS / "rmse_comparison.png",
    )

    plots.save_fig(
        plots.plot_predicted_vs_actual(
            actual,
            predictions,
        ),
        REPORTS / "predicted_vs_actual.png",
    )

    print(json.dumps(metrics, indent=2))


def save_recommendation_reports():
    plots.save_fig(
        plots.plot_top_recommendations(
            rec.top_recommended_counts("pmf")
        ),
        REPORTS / "top_recommendations.png",
    )


def build_user_outputs(ctx, selected_user_ids):
    for index, user_id in enumerate(selected_user_ids):
        rec.save_user_recommendations(user_id)

        if index == 0:
            comparison = rec.compare_models(user_id)

            plots.save_fig(
                plots.plot_user_comparison(
                    user_id,
                    comparison,
                ),
                REPORTS / "user_comparison.png",
            )


def main():
    ratings = load_ratings()

    user_ids, movie_ids = build_index(ratings)

    ratings = encode(
        ratings,
        user_ids,
        movie_ids,
    )

    shape = (
        len(user_ids),
        len(movie_ids),
    )

    train, test = split_ratings(
        ratings,
        0.2,
        RANDOM_STATE,
    )

    fit, val = split_ratings(
        train,
        0.1,
        RANDOM_STATE,
    )

    print(
        f"ratings={len(ratings)} "
        f"train={len(train)} "
        f"test={len(test)} "
        f"shape={shape}"
    )

    # Create and save normalized user-item matrix
    R_train = to_csr(train, *shape)

    normalized_matrix = center(
        R_train,
        user_means(R_train),
    )

    save_normalized(
        normalized_matrix,
        user_ids,
        movie_ids,
        PROCESSED / "user_item_matrix.csv",
    )

    # Select hyperparameters
    svd_k, svd_curve = select_svd(
        fit,
        val,
        shape,
    )

    pmf_selected, pmf_k, pmf_lam = select_pmf(
        fit,
        val,
        shape,
    )

    # Train final models on the full training split
    svd = SVDModel(svd_k).fit(R_train)

    pmf = PMFModel(
        k=pmf_k,
        lam=pmf_lam,
        n_iter=pmf_selected.best_iter,
    ).fit(R_train)

    # Evaluate models
    (
        actual,
        predictions,
        scores,
        metrics,
        extra_metrics,
    ) = evaluate_models(
        svd,
        pmf,
        test,
    )

    extra_metrics.update({
        "svd_k": svd_k,
        "pmf_k": pmf_k,
        "pmf_lambda": pmf_lam,
        "pmf_stop_iteration": pmf_selected.best_iter,
        "svd_learning_curve": [
            list(row)
            for row in svd_curve
        ],
        "pmf_history": pmf_selected.history,
    })

    # Save evaluation reports
    save_model_reports(
        metrics,
        extra_metrics,
        svd,
        pmf,
        actual,
        predictions,
        scores,
        pmf_selected,
    )

    # Load trained models and generate recommendation reports
    rec.get_context.cache_clear()

    ctx = rec.get_context()

    save_recommendation_reports()

    # Generate user recommendations and comparison
    selected_user_ids = [
        int(ctx.user_ids[index])
        for index in pick_users(test)
    ]

    build_user_outputs(
        ctx,
        selected_user_ids,
    )

    print("done; users:", selected_user_ids)


if __name__ == "__main__":
    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True,
    )

    main()
