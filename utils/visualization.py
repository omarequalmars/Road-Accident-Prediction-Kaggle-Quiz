"""
Visualization Utilities for SHAP and Feature Display

Technical Design:
- SHAP waterfall plots using matplotlib (Streamlit compatible)
- Feature cards with emoji icons for better UX
- Side-by-side comparison layouts

References:
- SHAP waterfall: https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/waterfall.html
- Streamlit columns: https://docs.streamlit.io/develop/api-reference/layout/st.columns
"""

import streamlit as st
import matplotlib.pyplot as plt
import shap
import numpy as np
import pandas as pd


# Feature emoji mapping for visual appeal
FEATURE_EMOJIS = {
    'weather': {
        'clear': '☀️',
        'rainy': '🌧️',
        'snowy': '❄️',
        'foggy': '🌫️',
        'cloudy': '☁️'
    },
    'time_of_day': {
        'morning': '🌅',
        'afternoon': '☀️',
        'evening': '🌆',
        'night': '🌙'
    },
    'road_type': {
        'urban': '🏙️',
        'rural': '🛣️',
        'highway': '🛤️',
        'residential': '🏘️'
    },
    'lighting': {
        'daylight': '☀️',
        'street_lights': '💡',
        'dark': '🌑',
        'dawn_dusk': '🌅'
    }
}


def get_feature_emoji(feature_name: str, feature_value) -> str:
    """
    Get emoji for a feature value.
    
    Args:
        feature_name: Name of the feature
        feature_value: Value of the feature
        
    Returns:
        Emoji string or empty string if no mapping
    """
    feature_value_lower = str(feature_value).lower().replace(' ', '_')
    
    if feature_name in FEATURE_EMOJIS:
        return FEATURE_EMOJIS[feature_name].get(feature_value_lower, '')
    
    return ''


def create_feature_card(scenario_dict: dict, container=None):
    """
    Display feature values as a styled card.
    
    Args:
        scenario_dict: Dictionary with feature names and values
        container: Streamlit container to render in (optional)
    """
    if container is None:
        container = st
    
    # Feature display order (raw features only, before encoding)
    raw_features = [k for k in scenario_dict.keys() if k != 'id']
    
    # Create styled markdown
    for feature in raw_features:
        value = scenario_dict[feature]
        emoji = get_feature_emoji(feature, value)
        
        # Format feature name
        feature_display = feature.replace('_', ' ').title()
        
        # Format value
        if isinstance(value, bool):
            value_display = "✅ Yes" if value else "❌ No"
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            value_display = f"{value}"
        else:
            value_display = str(value).replace('_', ' ').title()
        
        # Display with emoji
        container.markdown(f"{emoji} **{feature_display}:** {value_display}")


def plot_shap_waterfall(shap_values: np.ndarray, feature_names: list, 
                        feature_values: np.ndarray, base_value: float,
                        max_display: int = 10):
    """
    Create SHAP waterfall plot for a single prediction.
    
    Technical Note:
    - Waterfall shows cumulative effect of features
    - Positive values (red) increase risk
    - Negative values (blue) decrease risk
    
    Args:
        shap_values: Array of SHAP contributions
        feature_names: List of feature names
        feature_values: Array of feature values
        base_value: Expected value (baseline)
        max_display: Maximum number of features to display
        
    Returns:
        matplotlib Figure object
    """
    # Create SHAP Explanation object (required for new API)
    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=feature_values,
        feature_names=feature_names
    )
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Generate waterfall plot
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    
    plt.tight_layout()
    
    return plt.gcf()


def plot_shap_comparison(shap_data_a: dict, shap_data_b: dict, max_display: int = 8):
    """
    Create side-by-side SHAP waterfall plots for comparison.
    
    Args:
        shap_data_a: SHAP dictionary for scenario A
        shap_data_b: SHAP dictionary for scenario B
        max_display: Max features to show per plot
        
    Returns:
        Tuple of (fig_a, fig_b)
    """
    # Create individual plots
    fig_a = plot_shap_waterfall(
        shap_data_a['shap_values'],
        shap_data_a['feature_names'],
        shap_data_a['feature_values'],
        shap_data_a['base_value'],
        max_display=max_display
    )
    
    fig_b = plot_shap_waterfall(
        shap_data_b['shap_values'],
        shap_data_b['feature_names'],
        shap_data_b['feature_values'],
        shap_data_b['base_value'],
        max_display=max_display
    )
    
    return fig_a, fig_b


def display_top_shap_features(shap_values: np.ndarray, feature_names: list, 
                               n_top: int = 5, container=None):
    """
    Display top contributing features in text format.
    
    Args:
        shap_values: Array of SHAP contributions
        feature_names: List of feature names
        n_top: Number of top features to show
        container: Streamlit container (optional)
    """
    if container is None:
        container = st
    
    # Get
