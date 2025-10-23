"""
Advanced model architectures for exoplanet detection using transfer learning.
"""
from typing import Dict, Any, Optional, Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, applications
import mlflow
import mlflow.keras
from datetime import datetime


def create_transformer_block(inputs: tf.Tensor, head_size: int, num_heads: int, ff_dim: int, dropout: float = 0) -> tf.Tensor:
    """
    Create a Transformer block.
    
    Args:
        inputs: Input tensor
        head_size: Size of attention head
        num_heads: Number of attention heads
        ff_dim: Feed-forward dimension
        dropout: Dropout rate
        
    Returns:
        Output tensor
    """
    # Multi-head self attention
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=head_size,
        dropout=dropout
    )(inputs, inputs)
    
    # Add & normalize
    x = layers.LayerNormalization(epsilon=1e-6)(inputs + attention_output)
    
    # Feed-forward network
    ffn_output = layers.Dense(ff_dim, activation='relu')(x)
    ffn_output = layers.Dense(inputs.shape[-1])(ffn_output)
    
    # Add & normalize
    return layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)


def create_model(input_shape: tuple, model_type: str = 'transformer') -> tf.keras.Model:
    """
    Create an advanced model using transfer learning and modern architectures.
    
    Args:
        input_shape: Shape of the input data
        model_type: Type of model architecture ('transformer' or 'resnet')
        
    Returns:
        Compiled Keras model
    """
    if model_type == 'transformer':
        # Transformer-based model
        inputs = layers.Input(shape=input_shape)
        
        # Expand dimensions for CNN processing
        x = layers.Reshape((input_shape[0], input_shape[1]))(inputs)
        
        # Initial convolution to extract features
        x = layers.Conv1D(128, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # Transformer blocks
        for _ in range(4):
            x = create_transformer_block(x, head_size=32, num_heads=4, ff_dim=128, dropout=0.1)
        
        # Global pooling and final layers
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
    elif model_type == 'resnet':
        # ResNet-based model with transfer learning
        base_model = applications.ResNet50V2(
            include_top=False,
            weights='imagenet',
            input_shape=(input_shape[0], input_shape[1], 1)
        )
        
        # Freeze base model
        base_model.trainable = False
        
        # Create new model
        inputs = layers.Input(shape=input_shape)
        x = layers.Reshape((input_shape[0], input_shape[1], 1))(inputs)
        x = base_model(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    
    return model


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
    # Set up MLflow tracking
    if experiment_name:
        mlflow.set_experiment(experiment_name)
    
    # Generate unique model name
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_name = f"exoplanet_model_{timestamp}"
    
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params(params)
        
        # Create callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=params.get('patience', 10),
                restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=f'../models/{model_name}.h5',
                monitor='val_loss',
                save_best_only=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=params.get('epochs', 100),
            batch_size=params.get('batch_size', 32),
            callbacks=callbacks
        )
        
        # Log metrics
        for metric in ['loss', 'accuracy', 'auc', 'precision', 'recall']:
            mlflow.log_metric(f'final_{metric}', history.history[metric][-1])
            mlflow.log_metric(f'final_val_{metric}', history.history[f'val_{metric}'][-1])
        
        # Save model
        mlflow.keras.log_model(model, model_name)
        
        return history, f'../models/{model_name}.h5'


def load_model(model_path: str) -> tf.keras.Model:
    """
    Load a saved model.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Loaded Keras model
    """
    return tf.keras.models.load_model(model_path)