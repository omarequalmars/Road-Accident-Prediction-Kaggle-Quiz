"""
Pipeline Functions for Accident Risk Model

CRITICAL: These functions are used in the sklearn pipeline and MUST remain unchanged
after training. Any modifications require retraining the entire pipeline.

Technical Design:
- Functions are defined here (not in __main__) for pickle compatibility
- Each function is stateless and operates on DataFrame inputs
- Used by FunctionTransformer in the sklearn Pipeline

References:
- Sklearn FunctionTransformer: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.FunctionTransformer.html
- Pickle best practices: https://docs.python.org/3/library/pickle.html
"""

import pandas as pd
import numpy as np


def create_interaction_features(X):
    """
    Create interaction features from categorical columns.
    
    Domain Knowledge Justification:
    - Weather + Time: Risk varies by weather conditions at different times
      (e.g., rainy morning commute has different risk than rainy night)
    - Road + Lighting: Road type risk changes with visibility conditions
      (e.g., highway at night vs. residential street during day)
    
    Technical Implementation:
    - Concatenates string values with underscore separator
    - Applied BEFORE one-hot encoding for better interpretability
    - New columns added to original DataFrame
    
    Args:
        X: DataFrame with raw features
    
    Returns:
        DataFrame with additional interaction columns
        
    Example:
        Input: weather='rainy', time_of_day='morning'
        Output: weather_time='rainy_morning'
    """
    X = X.copy()
    
    # Weather-Time interaction
    if 'weather' in X.columns and 'time_of_day' in X.columns:
        X['weather_time'] = X['weather'].astype(str) + '_' + X['time_of_day'].astype(str)
    
    # Road-Lighting interaction
    if 'road_type' in X.columns and 'lighting' in X.columns:
        X['road_lighting'] = X['road_type'].astype(str) + '_' + X['lighting'].astype(str)
    
    return X


def convert_boolean_features(X):
    """
    Convert boolean columns to int8 for model compatibility.
    
    Technical Rationale:
    - LightGBM requires numeric input (doesn't accept bool dtype)
    - int8 reduces memory footprint (1 byte vs 8 bytes for int64)
    - Maintains interpretability (0=False, 1=True)
    
    Args:
        X: DataFrame with potential boolean columns
    
    Returns:
        DataFrame with booleans converted to int8
        
    Example:
        Input: road_signs_present=True
        Output: road_signs_present=1 (int8)
    """
    X = X.copy()
    bool_cols = X.select_dtypes(include=['bool']).columns
    for col in bool_cols:
        X[col] = X[col].astype(np.int8)
    return X


def drop_id_column(X):
    """
    Drop 'id' column for modeling.
    
    Technical Justification:
    - ID columns are identifiers, not features (no predictive value)
    - Must be removed before modeling to prevent data leakage
    - errors='ignore' handles cases where 'id' is already removed
    
    Args:
        X: DataFrame with 'id' column
    
    Returns:
        DataFrame without 'id' column
        
    Note:
        This function MUST be defined at module level (not lambda) for pickle compatibility
    """
    return X.drop(columns=['id'], errors='ignore')
