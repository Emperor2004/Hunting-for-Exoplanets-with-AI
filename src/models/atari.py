"""
Implementation of ATARI (Automated Time-series Analysis for Rapid Information) model.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


class MultiHeadSelfAttention(layers.Layer):
    """Multi-head self attention layer."""
    
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )
        self.layernorm = layers.LayerNormalization()
        self.add = layers.Add()
    
    def call(self, inputs):
        attention_output = self.attention(inputs, inputs)
        return self.add([inputs, attention_output])


def create_atari_model(input_shape: tuple, config: dict = None) -> Model:
    """
    Create ATARI model combining CNN and Transformer architectures.
    
    Args:
        input_shape: Shape of input data
        config: Model configuration dictionary
        
    Returns:
        Compiled Keras model
    """
    if config is None:
        config = {
            'learning_rate': 1e-4,
            'transformer_layers': 4,
            'heads': 8
        }
    
    inputs = layers.Input(shape=input_shape)
    
    # CNN feature extraction
    x = layers.Conv1D(64, 7, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    
    x = layers.Conv1D(128, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Transformer layers
    for _ in range(config['transformer_layers']):
        x = MultiHeadSelfAttention(128, config['heads'])(x)
        x = layers.LayerNormalization()(x)
    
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