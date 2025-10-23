"""
Main script for training and evaluating the model.
"""
import os
from typing import Tuple, Dict, Any

import numpy as np
from sklearn.model_selection import train_test_split

from data_processing.preprocess import load_data, preprocess_data
from models.model import create_cnn_model, train_model
from utils.visualization import plot_training_history, evaluate_model


def prepare_data(data_path: str, test_size: float = 0.2) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """
    Prepare data for training.

    Args:
        data_path: Path to the data file.
        test_size: Proportion of data to use for testing.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    # Load and preprocess data
    data = load_data(data_path)
    X, y = preprocess_data(data)
    
    # Split data
    return train_test_split(X, y, test_size=test_size, random_state=42)


def main():
    """Main function."""
    # Configuration
    data_path = os.path.join('data', 'exoplanet_data.csv')  # Update with your data file
    model_params = {
        'epochs': 100,
        'batch_size': 32
    }

    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(data_path)
    
    # Create and train model
    model = create_cnn_model(input_shape=(X_train.shape[1], 1))
    history = train_model(
        model, X_train, y_train,
        X_test, y_test,  # Using test set as validation set for simplicity
        model_params
    )
    
    # Evaluate model
    plot_training_history(history.history)
    y_pred = model.predict(X_test)
    report, conf_matrix = evaluate_model(y_test, y_pred)
    
    print("\nClassification Report:")
    for metric, values in report.items():
        if isinstance(values, dict):
            print(f"\n{metric}:")
            for k, v in values.items():
                print(f"  {k}: {v:.3f}")
        else:
            print(f"{metric}: {values:.3f}")


if __name__ == '__main__':
    main()