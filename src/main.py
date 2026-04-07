"""Train the canonical exoplanet classification model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.data_processing.preprocess import DEFAULT_DATASET, load_and_preprocess_data
from src.models.model import ModelConfig, create_cnn_model, generate_candidate_configs, train_model
from src.utils.evaluation import evaluate_predictions
from src.utils.visualization import plot_training_history


def run_cross_validated_autotuning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    input_shape: tuple[int, ...],
    *,
    epochs: int = 150,
    min_epochs: int = 100,
    folds: int = 5,
    max_candidates: int = 6,
    seed: int = 42,
) -> tuple[ModelConfig, list[dict[str, object]]]:
    """Search the hyperparameter space with stratified cross-validation."""

    candidate_configs = generate_candidate_configs(seed=seed, max_candidates=max_candidates)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    search_results: list[dict[str, object]] = []

    for candidate_index, config in enumerate(candidate_configs, start=1):
        print(f"\n[Autotune] Candidate {candidate_index}/{len(candidate_configs)}: {config.to_dict()}")
        fold_scores: list[float] = []
        fold_losses: list[float] = []

        for fold_index, (train_indices, val_indices) in enumerate(splitter.split(X_train, y_train), start=1):
            print(f"  Fold {fold_index}/{folds}")
            model = create_cnn_model(input_shape=input_shape, config=config)
            history, _ = train_model(
                model,
                X_train[train_indices],
                y_train[train_indices],
                X_train[val_indices],
                y_train[val_indices],
                params={
                    "epochs": epochs,
                    "min_epochs": min_epochs,
                    "patience": 20,
                    "batch_size": config.batch_size,
                    "verbose": 0,
                    "save_checkpoint": False,
                    "run_name": f"cv-candidate-{candidate_index}-fold-{fold_index}",
                },
            )

            best_auc = max(history.history.get("val_auc", [0.0]))
            best_loss = min(history.history.get("val_loss", [float("inf")]))
            fold_scores.append(float(best_auc))
            fold_losses.append(float(best_loss))

        result = {
            "config": config.to_dict(),
            "mean_val_auc": float(np.mean(fold_scores)),
            "std_val_auc": float(np.std(fold_scores)),
            "mean_val_loss": float(np.mean(fold_losses)),
            "fold_val_auc": fold_scores,
            "fold_val_loss": fold_losses,
        }
        search_results.append(result)
        print(
            f"  Candidate summary: mean_val_auc={result['mean_val_auc']:.4f}, "
            f"mean_val_loss={result['mean_val_loss']:.4f}"
        )

    best_result = max(search_results, key=lambda item: (item["mean_val_auc"], -item["mean_val_loss"]))
    best_config = ModelConfig(
        filters=tuple(best_result["config"]["filters"]),
        kernel_size=int(best_result["config"]["kernel_size"]),
        dense_units=int(best_result["config"]["dense_units"]),
        dropout_rate=float(best_result["config"]["dropout_rate"]),
        learning_rate=float(best_result["config"]["learning_rate"]),
        batch_size=int(best_result["config"]["batch_size"]),
    )

    return best_config, search_results


def main() -> None:
    """Train, autotune, cross-validate, evaluate, and persist the project model."""

    splits = load_and_preprocess_data(DEFAULT_DATASET, persist=True)
    epochs = 150
    min_epochs = 100

    best_config, search_results = run_cross_validated_autotuning(
        splits["X_train"],
        splits["y_train"],
        splits["input_shape"],
        epochs=epochs,
        min_epochs=min_epochs,
        folds=5,
        max_candidates=6,
    )

    print("\nBest configuration selected:")
    print(best_config.to_dict())

    model = create_cnn_model(input_shape=splits["input_shape"], config=best_config)
    history, model_path = train_model(
        model,
        splits["X_train"],
        splits["y_train"],
        splits["X_val"],
        splits["y_val"],
        params={
            "epochs": epochs,
            "min_epochs": min_epochs,
            "batch_size": best_config.batch_size,
            "patience": 20,
            "run_name": "kepler-koi-autotuned-final",
        },
    )

    predictions = model.predict(splits["X_test"], verbose=0)
    evaluation = evaluate_predictions(splits["y_test"], predictions)

    history_path = Path("models") / "training-history.html"
    tuning_path = Path("models") / "autotuning-results.json"
    plot_training_history(history.history, save_path=str(history_path))
    tuning_path.write_text(
        json.dumps(
            {
                "epochs": epochs,
                "min_epochs": min_epochs,
                "best_config": best_config.to_dict(),
                "search_results": search_results,
                "test_metrics": evaluation["metrics"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Training completed")
    print(f"Saved model: {model_path}")
    print(f"Saved history dashboard: {history_path}")
    print(f"Saved autotuning summary: {tuning_path}")
    print("Evaluation metrics:")
    for name, value in evaluation["metrics"].items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
