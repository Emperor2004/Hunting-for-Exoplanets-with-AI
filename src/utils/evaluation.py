"""
Utilities for model evaluation and comparison.
"""
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import tensorflow as tf


class ModelEvaluator:
    """Class to handle consistent model evaluation and comparison."""
    
    def __init__(self):
        self.results_df = pd.DataFrame(columns=[
            'model_name', 'configuration', 'accuracy', 'precision',
            'recall', 'f1_score', 'auc_roc', 'training_time'
        ])
    
    def evaluate_model(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        config: Dict = None
    ) -> Dict[str, float]:
        """
        Evaluate a model using multiple metrics.
        
        Args:
            model: The trained model to evaluate
            X: Features
            y: True labels
            model_name: Name of the model
            config: Model configuration/hyperparameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        # Get predictions
        y_pred_proba = model.predict(X)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'configuration': str(config) if config else 'default',
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'auc_roc': roc_auc_score(y, y_pred_proba)
        }
        
        # Add to results DataFrame
        self.results_df = pd.concat([
            self.results_df,
            pd.DataFrame([metrics])
        ], ignore_index=True)
        
        return metrics
    
    def get_best_model(self, metric: str = 'f1_score') -> Tuple[str, Dict]:
        """
        Get the best performing model based on specified metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (model name, configuration)
        """
        best_idx = self.results_df[metric].idxmax()
        best_result = self.results_df.iloc[best_idx]
        return best_result['model_name'], eval(best_result['configuration'])
    
    def get_comparison_table(self) -> pd.DataFrame:
        """Get formatted comparison table of all models."""
        return self.results_df.sort_values('f1_score', ascending=False)


def create_hyperparameter_grid(model_name: str) -> List[Dict]:
    """
    Create hyperparameter grid for specified model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        List of hyperparameter configurations
    """
    if model_name == 'AstroNet-K2':
        return [
            {'learning_rate': 1e-3, 'batch_size': 32, 'conv_filters': [32, 64, 128]},
            {'learning_rate': 1e-4, 'batch_size': 64, 'conv_filters': [64, 128, 256]},
            {'learning_rate': 1e-5, 'batch_size': 128, 'conv_filters': [128, 256, 512]}
        ]
    elif model_name == 'ATARI':
        return [
            {'learning_rate': 1e-3, 'transformer_layers': 2, 'heads': 4},
            {'learning_rate': 1e-4, 'transformer_layers': 4, 'heads': 8},
            {'learning_rate': 1e-5, 'transformer_layers': 6, 'heads': 12}
        ]
    elif model_name == 'ExoNet':
        return [
            {'learning_rate': 1e-3, 'attention_dim': 64, 'dense_units': [128, 64]},
            {'learning_rate': 1e-4, 'attention_dim': 128, 'dense_units': [256, 128]},
            {'learning_rate': 1e-5, 'attention_dim': 256, 'dense_units': [512, 256]}
        ]
    return []