"""
Model Loading Utilities with Caching

Technical Design:
- @st.cache_resource: Load pipeline once, persist across sessions
- SHAP TreeExplainer: Initialized once for efficiency
- Pipeline functions imported from pipeline_functions module for pickle compatibility

References:
- Streamlit caching: https://docs.streamlit.io/develop/concepts/architecture/caching
- SHAP TreeExplainer: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
"""

import streamlit as st
import joblib
import shap
import pandas as pd
import numpy as np
import json
from pathlib import Path
import sys

# CRITICAL: Import pipeline functions and register in __main__ namespace
# This allows joblib to find the functions when unpickling the pipeline
try:
    import pipeline_functions
    sys.modules['__main__'].create_interaction_features = pipeline_functions.create_interaction_features
    sys.modules['__main__'].convert_boolean_features = pipeline_functions.convert_boolean_features
    sys.modules['__main__'].drop_id_column = pipeline_functions.drop_id_column
except ImportError:
    st.error("❌ pipeline_functions.py not found! Make sure it's in the root directory.")
    st.stop()


@st.cache_resource
def load_pipeline(pipeline_path: str = "models/accident_risk_pipeline.joblib"):
    """
    Load trained LightGBM pipeline from disk.
    
    Caching Strategy:
    - @st.cache_resource ensures pipeline loads once per app lifecycle
    - Pipeline contains preprocessing + trained model
    - Returns immutable resource (model weights don't change)
    
    Args:
        pipeline_path: Path to saved joblib pipeline
        
    Returns:
        Trained sklearn Pipeline object
        
    Raises:
        FileNotFoundError: If pipeline file doesn't exist
    """
    try:
        pipeline = joblib.load(pipeline_path)
        print(f"✓ Pipeline loaded from {pipeline_path}")
        return pipeline
    except FileNotFoundError:
        st.error(f"❌ Pipeline file not found at {pipeline_path}")
        st.info("Run `python train_pipeline.py` to create the pipeline first.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading pipeline: {str(e)}")
        st.stop()


@st.cache_resource
def load_shap_explainer(_pipeline):
    """
    Initialize SHAP TreeExplainer for the trained model.
    
    Technical Justification:
    - TreeExplainer optimized for tree-based models (LightGBM/XGBoost)
    - Initialization is expensive (builds tree structure), so cache it
    - _pipeline prefix tells Streamlit not to hash this parameter (unhashable object)
    
    Args:
        _pipeline: Trained sklearn Pipeline (underscore prevents hashing)
        
    Returns:
        shap.TreeExplainer object
        
    References:
    - SHAP TreeExplainer: https://shap.readthedocs.io/en/latest/tree_explainer.html
    - Fast computation for tree models: O(TLD^2) where T=trees, L=leaves, D=depth
    """
    # Extract LightGBM model from pipeline
    lgb_model = _pipeline.named_steps['model']
    
    # Initialize explainer
    explainer = shap.TreeExplainer(lgb_model)
    print(f"✓ SHAP TreeExplainer initialized")
    
    # Handle expected_value (can be scalar or array)
    expected_value = explainer.expected_value
    if isinstance(expected_value, np.ndarray):
        if expected_value.size == 1:
            expected_value = expected_value.item()  # Convert single-element array to scalar
        else:
            expected_value = expected_value[0]  # For multi-output, take first
    
    print(f"  Expected value (baseline): {expected_value:.4f}")
    
    return explainer


@st.cache_data
def load_metadata(metadata_path: str = "models/model_metadata.json"):
    """
    Load model metadata (CV scores, features, etc.).
    
    Args:
        metadata_path: Path to JSON metadata file
        
    Returns:
        Dictionary with model information
    """
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"✓ Metadata loaded: CV RMSE = {metadata['cv_rmse_mean']:.6f}")
        return metadata
    except FileNotFoundError:
        st.warning(f"⚠️ Metadata file not found at {metadata_path}")
        return {}
    except Exception as e:
        st.warning(f"⚠️ Error loading metadata: {str(e)}")
        return {}


@st.cache_data
def load_sample_data(data_path: str = "data/sample_data.csv"):
    """
    Load sample training data for quiz generation.
    
    Args:
        data_path: Path to sample CSV file
        
    Returns:
        pandas DataFrame with sample records
    """
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Sample data loaded: {len(df)} records")
        return df
    except FileNotFoundError:
        st.warning(f"⚠️ Sample data not found at {data_path}")
        return pd.DataFrame()
    except Exception as e:
        st.warning(f"⚠️ Error loading sample data: {str(e)}")
        return pd.DataFrame()


def get_feature_names(pipeline):
    """
    Extract feature names after preprocessing.
    
    Technical Note:
    - After one-hot encoding, feature names change
    - This retrieves the final feature names that model sees
    
    Args:
        pipeline: Trained sklearn Pipeline
        
    Returns:
        List of feature names post-preprocessing
    """
    try:
        # Get feature names from preprocessor
        if hasattr(pipeline.named_steps['preprocessor'], 'get_feature_names_out'):
            feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
            return list(feature_names)
        else:
            # Fallback: return model's feature names
            return pipeline.named_steps['model'].feature_name_
    except Exception as e:
        st.warning(f"⚠️ Could not retrieve feature names: {str(e)}")
        return []


# Diagnostic function for debugging
def check_pipeline_health(pipeline):
    """
    Verify pipeline is loaded correctly and ready for predictions.
    
    Args:
        pipeline: Loaded sklearn Pipeline
        
    Returns:
        Boolean indicating pipeline health
    """
    checks = {
        'has_model': 'model' in pipeline.named_steps,
        'has_preprocessor': 'preprocessor' in pipeline.named_steps,
        'model_fitted': hasattr(pipeline.named_steps.get('model'), 'booster_'),
    }
    
    all_passed = all(checks.values())
    
    if not all_passed:
        st.error("❌ Pipeline health check failed:")
        for check, passed in checks.items():
            st.write(f"  {check}: {'✓' if passed else '✗'}")
    
    return all_passed
