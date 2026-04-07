"""
Enhanced visualization utilities for exoplanet detection project.
"""
from typing import Tuple, Dict, Optional, List
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.utils.evaluation import evaluate_predictions


def plot_training_history(history: Dict[str, list], save_path: Optional[str] = None) -> None:
    """
    Plot training history with interactive Plotly visualization.
    
    Args:
        history: Training history dictionary
        save_path: Optional path to save the plot
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Model Loss', 'Model Accuracy', 'Model AUC', 'Model Precision-Recall')
    )
    
    # Plot loss
    fig.add_trace(
        go.Scatter(y=history['loss'], name='Training Loss'),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(y=history['val_loss'], name='Validation Loss'),
        row=1, col=1
    )
    
    # Plot accuracy
    fig.add_trace(
        go.Scatter(y=history['accuracy'], name='Training Accuracy'),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(y=history['val_accuracy'], name='Validation Accuracy'),
        row=1, col=2
    )
    
    # Plot AUC
    fig.add_trace(
        go.Scatter(y=history['auc'], name='Training AUC'),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(y=history['val_auc'], name='Validation AUC'),
        row=2, col=1
    )
    
    # Plot Precision-Recall
    fig.add_trace(
        go.Scatter(y=history['precision'], name='Training Precision'),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(y=history['recall'], name='Training Recall'),
        row=2, col=2
    )
    
    fig.update_layout(height=800, width=1200, title_text="Model Training History")
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot confusion matrix with Plotly.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Optional path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Negative', 'Positive'],
        y=['Negative', 'Positive'],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16},
        colorscale='Viridis'
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        width=600,
        height=600
    )
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()


def plot_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot ROC curve with Plotly.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Optional path to save the plot
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        name=f'ROC curve (AUC = {roc_auc:.3f})',
        mode='lines'
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name='Random Guess',
        mode='lines',
        line=dict(dash='dash')
    ))
    
    fig.update_layout(
        title='Receiver Operating Characteristic',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=800,
        height=600
    )
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()


def plot_feature_importance(feature_names: List[str], importances: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot feature importance with Plotly.
    
    Args:
        feature_names: List of feature names
        importances: Feature importance scores
        save_path: Optional path to save the plot
    """
    fig = go.Figure(go.Bar(
        x=importances,
        y=feature_names,
        orientation='h'
    ))
    
    fig.update_layout(
        title='Feature Importance',
        xaxis_title='Importance Score',
        yaxis_title='Feature',
        width=1000,
        height=600
    )
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()


def plot_prediction_distribution(
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    save_path: Optional[str] = None
) -> None:
    """
    Plot distribution of prediction probabilities.
    
    Args:
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold
        save_path: Optional path to save the plot
    """
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=y_pred_proba,
        name='Predictions',
        nbinsx=50
    ))
    
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        annotation_text="Decision Threshold"
    )
    
    fig.update_layout(
        title='Distribution of Prediction Probabilities',
        xaxis_title='Probability',
        yaxis_title='Count',
        width=800,
        height=600
    )
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()


def visualize_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    prediction: Optional[float] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Visualize light curve data with Plotly.
    
    Args:
        time: Time measurements
        flux: Flux measurements
        prediction: Optional model prediction probability
        save_path: Optional path to save the plot
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=time,
        y=flux,
        mode='lines',
        name='Light Curve'
    ))
    
    title = 'Light Curve'
    if prediction is not None:
        title += f' (Exoplanet Probability: {prediction:.3f})'
    
    fig.update_layout(
        title=title,
        xaxis_title='Time',
        yaxis_title='Flux',
        width=1000,
        height=400
    )
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()
