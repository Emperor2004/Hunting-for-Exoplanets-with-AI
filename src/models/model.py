"""Canonical model utilities for training, tuning, and inference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

try:
    import mlflow
    import mlflow.keras
except Exception:  # pragma: no cover - optional dependency at runtime
    mlflow = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ARTIFACT_DIR = PROJECT_ROOT / "models"
MODEL_ARTIFACT_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class ModelConfig:
    """Model hyperparameters for autotuning."""

    filters: Tuple[int, int] = (64, 128)
    kernel_size: int = 3
    dense_units: int = 128
    dropout_rate: float = 0.3
    learning_rate: float = 1e-3
    batch_size: int = 32

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filters": list(self.filters),
            "kernel_size": self.kernel_size,
            "dense_units": self.dense_units,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
        }


def create_cnn_model(
    input_shape: tuple[int, ...],
    config: Optional[ModelConfig] = None,
) -> tf.keras.Model:
    """Create a batch-normalized 1D CNN suited to engineered light-curve features."""

    config = config or ModelConfig()

    inputs = layers.Input(shape=input_shape)
    x = inputs
    for index, filters in enumerate(config.filters):
        x = layers.Conv1D(filters, config.kernel_size, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(name=f"bn_conv_{index + 1}")(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv1D(filters, config.kernel_size, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(name=f"bn_refine_{index + 1}")(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(pool_size=2, padding="same")(x)
        x = layers.Dropout(config.dropout_rate * 0.5)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(config.dense_units, use_bias=False)(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(config.dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="exoplanet_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def create_model(
    input_shape: tuple[int, ...],
    model_type: str = "cnn",
    config: Optional[ModelConfig] = None,
) -> tf.keras.Model:
    """Create the canonical project model."""

    if model_type != "cnn":
        raise ValueError(f"Unsupported model type '{model_type}'. Use 'cnn'.")
    return create_cnn_model(input_shape, config=config)


def generate_candidate_configs(
    seed: int = 42,
    max_candidates: int = 6,
) -> List[ModelConfig]:
    """Create a bounded hyperparameter search space for self-tuning."""

    base_configs = [
        ModelConfig(filters=(64, 128), kernel_size=3, dense_units=128, dropout_rate=0.30, learning_rate=1e-3, batch_size=32),
        ModelConfig(filters=(64, 128), kernel_size=5, dense_units=128, dropout_rate=0.35, learning_rate=7e-4, batch_size=32),
        ModelConfig(filters=(96, 160), kernel_size=3, dense_units=160, dropout_rate=0.30, learning_rate=5e-4, batch_size=32),
        ModelConfig(filters=(96, 192), kernel_size=5, dense_units=192, dropout_rate=0.35, learning_rate=3e-4, batch_size=48),
    ]

    rng = np.random.default_rng(seed)
    while len(base_configs) < max_candidates:
        filters = (
            int(rng.choice([64, 80, 96])),
            int(rng.choice([128, 160, 192])),
        )
        config = ModelConfig(
            filters=filters,
            kernel_size=int(rng.choice([3, 5])),
            dense_units=int(rng.choice([96, 128, 160, 192])),
            dropout_rate=float(rng.choice([0.25, 0.30, 0.35, 0.40])),
            learning_rate=float(rng.choice([1e-3, 7e-4, 5e-4, 3e-4])),
            batch_size=int(rng.choice([32, 48, 64])),
        )
        if config not in base_configs:
            base_configs.append(config)

    return base_configs[:max_candidates]


def train_model(
    model: tf.keras.Model,
    X_train: tf.Tensor,
    y_train: tf.Tensor,
    X_val: tf.Tensor,
    y_val: tf.Tensor,
    params: Dict[str, Any],
    experiment_name: Optional[str] = None
) -> Tuple[tf.keras.callbacks.History, str]:
    """
    Train the model with MLflow tracking.
    
    Args:
        model: The model to train
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        params: Training parameters
        experiment_name: MLflow experiment name
        
    Returns:
        Tuple of (training history, model artifact path)
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint_path = Path(params.get("output_path") or (MODEL_ARTIFACT_DIR / f"exoplanet-model-{timestamp}.keras"))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = params.get("epochs", 150)
    min_epochs = params.get("min_epochs", 100)
    patience = params.get("patience", 20)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            start_from_epoch=min_epochs,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
        ),
    ]

    if params.get("save_checkpoint", True):
        callbacks.insert(
            1,
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
            ),
        )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=params.get("batch_size", 32),
        callbacks=callbacks,
        verbose=params.get("verbose", 1),
    )

    if mlflow is not None and params.get("use_mlflow", False):
        if experiment_name:
            mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=params.get("run_name")):
            mlflow.log_params(params)
            for metric_name, values in history.history.items():
                if values:
                    mlflow.log_metric(f"final_{metric_name}", float(values[-1]))
            if params.get("save_checkpoint", True) and checkpoint_path.exists():
                mlflow.log_artifact(str(checkpoint_path))

    return history, str(checkpoint_path)


def load_model(model_path: str | Path) -> tf.keras.Model:
    """
    Load a saved model.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Loaded Keras model
    """
    return tf.keras.models.load_model(str(model_path))
