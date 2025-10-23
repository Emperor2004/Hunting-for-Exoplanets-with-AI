"""
Transfer learning utilities and pre-trained model loaders for exoplanet detection.
"""
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras import layers, Model
import requests
import os

def get_pretrained_astronet():
    """
    Load pre-trained AstroNet model from NASA's public repository.
    Uses weights trained on the full Kepler dataset.
    """
    # Get absolute paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    weights_dir = os.path.join(project_root, 'models', 'pretrained')
    weights_path = os.path.join(weights_dir, 'astronet_weights.h5')
    
    # Create weights directory if it doesn't exist
    os.makedirs(weights_dir, exist_ok=True)
    
    # NASA's AstroNet base URL
    ASTRONET_URL = "https://storage.googleapis.com/astronet-k2/astronet_k2_weights"
    
    # Create base model architecture
    base_model = tf.keras.Sequential([
        layers.Input(shape=(None, 1)),
        layers.Conv1D(64, 5, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 5, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling1D(2)
    ])
    
    # Download pre-trained weights if not exists
    if not os.path.exists(weights_path):
        print(f"Downloading AstroNet weights to {weights_path}...")
        response = requests.get(ASTRONET_URL)
        with open(weights_path, 'wb') as f:
            f.write(response.content)
        print("Download complete.")
    
    # Load pre-trained weights
    base_model.load_weights(weights_path)
    
    # Freeze base model layers
    base_model.trainable = False
    
    return base_model

def get_pretrained_vision_transformer(input_shape):
    """
    Load pre-trained Vision Transformer model and adapt it for time series.
    Uses weights from ImageNet for transfer learning.
    """
    # Get absolute paths for caching
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    cache_dir = os.path.join(project_root, 'models', 'pretrained', 'vit_cache')
    
    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)
    
    # Set TensorFlow Hub cache directory
    os.environ['TFHUB_CACHE_DIR'] = cache_dir
    
    # Load pre-trained ViT from TensorFlow Hub
    print("Loading ViT model (this may take a few moments)...")
    vit_url = "https://tfhub.dev/google/vit_b16/1"
    vit_layer = hub.KerasLayer(vit_url, trainable=False)
    
    # Create model with 1D convolution to adapt time series to image-like input
    inputs = layers.Input(shape=input_shape)
    
    # Convert 1D time series to 2D image-like representation
    x = layers.Conv1D(64, 16, strides=8)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    # Reshape to square image-like representation
    target_size = 224  # ViT expected input size
    x = layers.Reshape((target_size, target_size, 1))(x)
    x = layers.Conv2D(3, 1)(x)  # Convert to 3 channels for ViT
    
    # Apply ViT
    x = vit_layer(x)
    
    # Add classification head
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    return Model(inputs=inputs, outputs=outputs)

def get_pretrained_exonet():
    """
    Load pre-trained ExoNet model from public repository.
    Uses weights trained on combined Kepler and TESS data.
    """
    # Get absolute paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    weights_dir = os.path.join(project_root, 'models', 'pretrained')
    weights_path = os.path.join(weights_dir, 'exonet_weights.h5')
    
    # Create weights directory if it doesn't exist
    os.makedirs(weights_dir, exist_ok=True)
    
    # ExoNet base URL
    EXONET_URL = "https://storage.googleapis.com/exonet/exonet_weights"
    
    # Create base model with inception-style blocks
    inputs = layers.Input(shape=(None, 1))
    
    # First inception block
    conv1_1 = layers.Conv1D(32, 3, padding='same')(inputs)
    conv1_2 = layers.Conv1D(32, 5, padding='same')(inputs)
    conv1_3 = layers.Conv1D(32, 7, padding='same')(inputs)
    concat1 = layers.Concatenate()([conv1_1, conv1_2, conv1_3])
    
    # Second inception block
    conv2_1 = layers.Conv1D(64, 3, padding='same')(concat1)
    conv2_2 = layers.Conv1D(64, 5, padding='same')(concat1)
    concat2 = layers.Concatenate()([conv2_1, conv2_2])
    
    # Global pooling
    pooled = layers.GlobalAveragePooling1D()(concat2)
    
    # Create model
    base_model = Model(inputs=inputs, outputs=pooled)
    
    # Download and load pre-trained weights
    if not os.path.exists(weights_path):
        print(f"Downloading ExoNet weights to {weights_path}...")
        response = requests.get(EXONET_URL)
        with open(weights_path, 'wb') as f:
            f.write(response.content)
        print("Download complete.")
    
    base_model.load_weights(weights_path)
    base_model.trainable = False
    
    return base_model

def create_transfer_learning_model(model_name: str, input_shape: tuple, config: dict = None) -> Model:
    """
    Create a transfer learning model using pre-trained weights.
    
    Args:
        model_name: Name of the pre-trained model to use
        input_shape: Shape of input data
        config: Model configuration dictionary
        
    Returns:
        Compiled Keras model
    """
    if config is None:
        config = {
            'learning_rate': 1e-4,
            'fine_tune_layers': 2  # Number of layers to fine-tune
        }
    
    # Get pre-trained base model
    if model_name == 'AstroNet-K2':
        base_model = get_pretrained_astronet()
    elif model_name == 'ViT':
        return get_pretrained_vision_transformer(input_shape)
    elif model_name == 'ExoNet':
        base_model = get_pretrained_exonet()
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    # Add new classification head
    x = base_model.output
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = Model(base_model.input, outputs)
    
    # Optionally unfreeze some layers for fine-tuning
    if config.get('fine_tune_layers', 0) > 0:
        for layer in model.layers[-config['fine_tune_layers']:]:
            layer.trainable = True
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC()]
    )
    
    return model