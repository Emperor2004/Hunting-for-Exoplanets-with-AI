"""
Implementation of ExoNet model with attention mechanisms.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


class AttentionLayer(layers.Layer):
    """Custom attention layer for time series data."""
    
    def __init__(self, units):
        super().__init__()
        self.W = layers.Dense(units)
        self.V = layers.Dense(1)
    
    def call(self, inputs):
        # Calculate attention scores
        score = self.V(tf.nn.tanh(self.W(inputs)))
        attention_weights = tf.nn.softmax(score, axis=1)
        
        # Apply attention weights
        context_vector = attention_weights * inputs
        return context_vector


def create_exonet(input_shape: tuple, config: dict = None) -> Model:
    """
    Create ExoNet model with attention mechanism.
    
    Args:
        input_shape: Shape of input data
        config: Model configuration dictionary
        
    Returns:
        Compiled Keras model
    """
    if config is None:
        config = {
            'learning_rate': 1e-4,
            'attention_dim': 128,
            'dense_units': [256, 128]
        }
    
    inputs = layers.Input(shape=input_shape)
    
    # CNN feature extraction with inception-style parallel paths
    # Path 1: Small kernel
    conv1 = layers.Conv1D(64, 3, padding='same')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.Activation('relu')(conv1)
    
    # Path 2: Medium kernel
    conv2 = layers.Conv1D(64, 5, padding='same')(inputs)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.Activation('relu')(conv2)
    
    # Path 3: Large kernel
    conv3 = layers.Conv1D(64, 7, padding='same')(inputs)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.Activation('relu')(conv3)
    
    # Concatenate parallel paths
    x = layers.Concatenate()([conv1, conv2, conv3])
    x = layers.MaxPooling1D(2)(x)
    
    # Second conv block
    x = layers.Conv1D(128, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Apply attention
    x = AttentionLayer(config['attention_dim'])(x)
    
    # Dense layers
    x = layers.Flatten()(x)
    for units in config['dense_units']:
        x = layers.Dense(units, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC()]
    )
    
    return model