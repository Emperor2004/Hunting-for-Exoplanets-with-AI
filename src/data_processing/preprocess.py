"""
Enhanced data preprocessing utilities for exoplanet detection models.
Includes data fusion, feature engineering, and augmentation capabilities.
"""
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from scipy import signal


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw data from Kepler KOI and PS datasets.
    
    Returns:
        Tuple of (kepler_df, ps_df)
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    data_dir = os.path.join(project_root, 'data')
    
    # Load Kepler KOI data
    kepler_df = pd.read_csv(os.path.join(data_dir, 'kepler_koi.csv'), comment='#')
    
    # Load PS data
    ps_df = pd.read_csv(os.path.join(data_dir, 'PS_2025.09.23_11.23.14.csv'))
    
    return kepler_df, ps_df


def load_and_preprocess_data() -> Dict[str, np.ndarray]:
    """
    Load and preprocess data for all models.
    
    Returns:
        Dictionary containing preprocessed data splits
    """
    # Load raw data first
    kepler_df, ps_df = load_raw_data()
    
    # Create feature matrix X and target vector y
    features = [
        'koi_period',           # Orbital period
        'koi_depth',           # Transit depth
        'koi_prad',            # Planetary radius
        'koi_teq',             # Equilibrium temperature
        'koi_duration',        # Transit duration
        'koi_impact',          # Impact parameter
        'koi_incl',           # Orbital inclination
        'koi_srad',           # Stellar radius
        'koi_smass',          # Stellar mass
        'koi_steff'           # Stellar effective temperature
    ]
    
    # Engineer additional features
    kepler_df = engineer_features(kepler_df)
    
    # Create feature matrix X and target vector y
    X = kepler_df[features]
    y = (kepler_df['koi_disposition'] == 'CONFIRMED').astype(int)
    
    # Handle missing values using robust strategies
    X = X.fillna(X.median())
    
    # Use RobustScaler to handle outliers better
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data into train, validation, and test sets
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )
    
    # Reshape for deep learning models (add channel dimension)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    # Save processed data
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'input_shape': X_train.shape[1:],
        'scaler': scaler
    }