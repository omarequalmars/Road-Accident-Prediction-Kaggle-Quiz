"""
Prediction and SHAP Value Extraction

Technical Design:
- Convert raw feature dicts → DataFrame → predictions
- Extract SHAP values for individual predictions
- Compare two scenarios and determine which is riskier

References:
- SHAP for single predictions: https://shap.readthedocs.io/en/latest/
- LightGBM prediction: https://lightgbm.readthedocs.io/
"""

import pandas as pd
import numpy as np
import streamlit as st


def features_dict_to_dataframe(features_dict: dict) -> pd.DataFrame:
    """
    Convert feature dictionary to single-row DataFrame.
    
    Pipeline expects DataFrame input with correct column names.
    
    Args:
        features_dict: Dictionary with feature names as keys
        
    Returns:
        Single-row pandas DataFrame
    """
    return pd.DataFrame([features_dict])


def predict_single(features_dict: dict, pipeline) -> float:
    """
    Generate prediction for a single scenario.
    
    Args:
        features_dict: Raw features (before preprocessing)
        pipeline: Trained sklearn Pipeline
        
    Returns:
        Predicted accident risk (0.0 to 1.0)
    """
    # Convert to DataFrame
    df = features_dict_to_dataframe(features_dict)
    
    # Get prediction
    prediction = pipeline.predict(df)[0]
    
    return float(prediction)


def get_shap_values(features_dict: dict, pipeline, explainer):
    """
    Calculate SHAP values for a single prediction.
    
    Technical Process:
    1. Apply preprocessing (interactions, encoding, etc.)
    2. Get transformed features (what model actually sees)
    3. Calculate SHAP values using TreeExplainer
    4. Return SHAP values + feature names
    
    Args:
        features_dict: Raw features
        pipeline: Trained sklearn Pipeline
        explainer: SHAP TreeExplainer
        
    Returns:
        Dictionary with:
        - shap_values: numpy array of SHAP contributions
        - feature_names: list of feature names (post-preprocessing)
        - feature_values: numpy array of feature values
        - base_value: expected value (baseline prediction)
    """
    # Convert to DataFrame
    df = features_dict_to_dataframe(features_dict)
    
    # Apply preprocessing (everything except model)
    # Get all steps except the final 'model' step
    preprocessor_steps = pipeline[:-1]
    transformed_features = preprocessor_steps.transform(df)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(transformed_features)
    
    # Handle case where SHAP returns 2D array for single prediction
    if len(shap_values.shape) > 1:
        shap_values = shap_values[0]  # Get first row
    
    # Get feature names after preprocessing
    try:
        if hasattr(pipeline.named_steps['preprocessor'], 'get_feature_names_out'):
            feature_names = list(pipeline.named_steps['preprocessor'].get_feature_names_out())
        else:
            feature_names = [f"feature_{i}" for i in range(len(shap_values))]
    except:
        feature_names = [f"feature_{i}" for i in range(len(shap_values))]
    
    return {
        'shap_values': shap_values,
        'feature_names': feature_names,
        'feature_values': transformed_features[0] if hasattr(transformed_features, '__getitem__') else transformed_features.toarray()[0],
        'base_value': explainer.expected_value
    }


def get_top_features(shap_values: np.ndarray, feature_names: list, n_top: int = 5):
    """
    Get top N features by absolute SHAP value.
    
    Args:
        shap_values: Array of SHAP contributions
        feature_names: List of feature names
        n_top: Number of top features to return
        
    Returns:
        List of tuples: (feature_name, shap_value)
    """
    # Get absolute values for ranking
    abs_shap = np.abs(shap_values)
    
    # Get indices of top features
    top_indices = np.argsort(abs_shap)[-n_top:][::-1]
    
    # Create list of (name, value) tuples
    top_features = [
        (feature_names[i], float(shap_values[i]))
        for i in top_indices
    ]
    
    return top_features


def compare_scenarios(scenario_a: dict, scenario_b: dict, pipeline, explainer):
    """
    Compare two scenarios and determine which is riskier.
    
    This is the core function for the quiz logic.
    
    Args:
        scenario_a: Feature dict for first scenario
        scenario_b: Feature dict for second scenario
        pipeline: Trained sklearn Pipeline
        explainer: SHAP TreeExplainer
        
    Returns:
        Dictionary with:
        - pred_a: Prediction for scenario A
        - pred_b: Prediction for scenario B
        - shap_a: SHAP analysis for scenario A
        - shap_b: SHAP analysis for scenario B
        - correct_answer: 'A', 'B', or 'equal'
        - difference: Absolute difference in predictions
        - riskier_scenario: 'A' or 'B' (if not equal)
    """
    # Get predictions
    pred_a = predict_single(scenario_a, pipeline)
    pred_b = predict_single(scenario_b, pipeline)
    
    # Get SHAP values
    shap_a = get_shap_values(scenario_a, pipeline, explainer)
    shap_b = get_shap_values(scenario_b, pipeline, explainer)
    
    # Determine correct answer
    difference = abs(pred_a - pred_b)
    
    # Threshold for "equal risk" (within 0.05 is considered equal)
    EQUAL_THRESHOLD = 0.05
    
    if difference < EQUAL_THRESHOLD:
        correct_answer = 'equal'
        riskier_scenario = None
    elif pred_a > pred_b:
        correct_answer = 'A'
        riskier_scenario = 'A'
    else:
        correct_answer = 'B'
        riskier_scenario = 'B'
    
    return {
        'pred_a': pred_a,
        'pred_b': pred_b,
        'shap_a': shap_a,
        'shap_b': shap_b,
        'correct_answer': correct_answer,
        'difference': difference,
        'riskier_scenario': riskier_scenario,
        'expected_value': shap_a['base_value']  # Same for both
    }


def check_user_answer(user_choice: str, correct_answer: str) -> bool:
    """
    Check if user's prediction matches correct answer.
    
    Args:
        user_choice: User's selection ('A', 'B', or 'equal')
        correct_answer: Correct answer ('A', 'B', or 'equal')
        
    Returns:
        Boolean indicating correctness
    """
    return user_choice.lower() == correct_answer.lower()


def format_prediction_text(prediction: float) -> tuple:
    """
    Format prediction value with risk level label and color.
    
    Args:
        prediction: Risk value (0.0 to 1.0)
        
    Returns:
        Tuple of (label, color) for display
    """
    if prediction < 0.3:
        return "Low Risk", "green"
    elif prediction < 0.6:
        return "Moderate Risk", "orange"
    else:
        return "High Risk", "red"
