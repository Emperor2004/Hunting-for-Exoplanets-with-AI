"""
Implementation of AstroNet-K2 model for exoplanet detection.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def create_astronet_k2(input_shape: tuple, config: dict = None) -> Model:
    """
    Create AstroNet-K2 model with residual connections.
    
    Args:
        input_shape: Shape of input data
        config: Model configuration dictionary
        
    Returns:
        Compiled Keras model
    """
    if config is None:
        config = {
            'learning_rate': 1e-4,
            'batch_size': 64,
            'conv_filters': [64, 128, 256]
        }
    
    inputs = layers.Input(shape=input_shape)
    
    # Initial convolution
    x = layers.Conv1D(config['conv_filters'][0], 5, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Residual blocks
    for filters in config['conv_filters'][1:]:
        # Residual branch
        res = layers.Conv1D(filters, 1, padding='same')(x)
        res = layers.BatchNormalization()(res)
        
        # Main branch
        x = layers.Conv1D(filters, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv1D(filters, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Add residual
        x = layers.Add()([x, res])
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling1D(2)(x)
    
    # Global pooling and dense layers
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC()]
    )
    
    return model