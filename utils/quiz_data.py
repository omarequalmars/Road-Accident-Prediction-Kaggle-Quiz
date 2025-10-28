"""
Quiz Data Generation and Management

Technical Design:
- Load sample data from training set
- Generate meaningful scenario pairs (sufficient risk difference)
- Optionally load pre-curated pairs from JSON

References:
- Kaggle best practices: Create diverse test scenarios for model evaluation
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import streamlit as st


def load_quiz_scenarios(json_path: str = "data/quiz_scenarios.json"):
    """
    Load pre-curated quiz scenarios from JSON file.
    
    JSON Format:
    {
        "scenarios": [
            {
                "question_id": 1,
                "scenario_a": {...feature dict...},
                "scenario_b": {...feature dict...},
                "description_a": "Text description",
                "description_b": "Text description"
            },
            ...
        ]
    }
    
    Args:
        json_path: Path to JSON file with scenarios
        
    Returns:
        List of scenario pairs or None if file doesn't exist
    """
    json_file = Path(json_path)
    
    if json_file.exists():
        with open(json_file, 'r') as f:
            data = json.load(f)
        print(f"✓ Loaded {len(data.get('scenarios', []))} pre-curated scenarios")
        return data.get('scenarios', [])
    else:
        print(f"⚠️ No pre-curated scenarios found at {json_path}")
        return None


def generate_random_pair(sample_data: pd.DataFrame, min_difference: float = 0.10):
    """
    Generate a random scenario pair from sample data.
    
    Selection Criteria:
    - Two random samples from dataset
    - Ensure meaningful difference in risk (|pred_a - pred_b| > threshold)
    - Avoid identical or near-identical scenarios
    
    Args:
        sample_data: DataFrame with training samples (must include target column)
        min_difference: Minimum risk difference to consider scenarios distinct
        
    Returns:
        Tuple of (scenario_a_dict, scenario_b_dict)
    """
    if len(sample_data) < 2:
        raise ValueError("Sample data must have at least 2 records")
    
    # Identify target column (assumed to be 'accident_risk' or similar)
    target_col = 'accident_risk'
    if target_col not in sample_data.columns:
        # Try to find target column (one that's numeric and in [0, 1] range)
        potential_targets = [col for col in sample_data.columns 
                            if sample_data[col].dtype in ['float64', 'float32']
                            and sample_data[col].between(0, 1).all()]
        if potential_targets:
            target_col = potential_targets[0]
        else:
            raise ValueError("Cannot identify target column")
    
    # Try to find pair with sufficient difference (max 50 attempts)
    for _ in range(50):
        # Sample two random rows
        indices = sample_data.sample(n=2).index
        row_a = sample_data.loc[indices[0]]
        row_b = sample_data.loc[indices[1]]
        
        # Check if difference is sufficient
        risk_a = row_a[target_col]
        risk_b = row_b[target_col]
        
        if abs(risk_a - risk_b) >= min_difference:
            # Convert to dictionaries (exclude target column)
            scenario_a = row_a.drop(target_col).to_dict()
            scenario_b = row_b.drop(target_col).to_dict()
            
            return scenario_a, scenario_b
    
    # If no suitable pair found, just return two random samples
    st.warning("⚠️ Could not find pair with sufficient risk difference, using random pair")
    indices = sample_data.sample(n=2).index
    row_a = sample_data.loc[indices[0]]
    row_b = sample_data.loc[indices[1]]
    
    scenario_a = row_a.drop(target_col).to_dict()
    scenario_b = row_b.drop(target_col).to_dict()
    
    return scenario_a, scenario_b


def create_curated_scenarios(sample_data: pd.DataFrame, n_pairs: int = 10):
    """
    Create a set of curated scenario pairs with educational value.
    
    Strategy:
    - Mix of easy, medium, hard comparisons
    - Cover different feature contrasts (weather, time, road type, etc.)
    - Ensure diversity in risk levels
    
    Args:
        sample_data: DataFrame with training samples
        n_pairs: Number of scenario pairs to generate
        
    Returns:
        List of dictionaries with scenario pairs
        
    Raises:
        ValueError: If sample_data is empty or missing target column
    """
    if len(sample_data) == 0:
        raise ValueError("Sample data is empty")
    
    # Identify target column with multiple fallback strategies
    target_col = None
    
    # Strategy 1: Look for 'accident_risk' column explicitly
    if 'accident_risk' in sample_data.columns:
        target_col = 'accident_risk'
    else:
        # Strategy 2: Find numeric column in [0, 1] range
        potential_targets = [
            col for col in sample_data.columns 
            if sample_data[col].dtype in ['float64', 'float32', 'float16']
            and sample_data[col].min() >= 0 
            and sample_data[col].max() <= 1
        ]
        
        if potential_targets:
            target_col = potential_targets[0]
        else:
            # Strategy 3: Last column (common convention)
            target_col = sample_data.columns[-1]
    
    print(f"Using target column: {target_col}")
    
    # Verify target column exists
    if target_col not in sample_data.columns:
        raise ValueError(f"Target column '{target_col}' not found in sample data")
    
    scenarios = []
    
    try:
        # Strategy 1: High risk vs Low risk (easy questions)
        n_easy = max(1, n_pairs // 3)
        high_risk = sample_data.nlargest(n_easy, target_col)
        low_risk = sample_data.nsmallest(n_easy, target_col)
        
        for i in range(min(len(high_risk), len(low_risk))):
            scenario_a = high_risk.iloc[i].drop(target_col).to_dict()
            scenario_b = low_risk.iloc[i].drop(target_col).to_dict()
            
            scenarios.append({
                'question_id': len(scenarios) + 1,
                'scenario_a': scenario_a,
                'scenario_b': scenario_b,
                'difficulty': 'easy'
            })
        
        # Strategy 2: Moderate risk comparisons (medium/hard questions)
        moderate_risk = sample_data[
            (sample_data[target_col] > 0.3) & (sample_data[target_col] < 0.7)
        ]
        
        if len(moderate_risk) >= 2:
            # Generate remaining pairs
            remaining_pairs = n_pairs - len(scenarios)
            
            for _ in range(remaining_pairs):
                if len(moderate_risk) >= 2:
                    pair = moderate_risk.sample(n=2)
                    scenario_a = pair.iloc[0].drop(target_col).to_dict()
                    scenario_b = pair.iloc[1].drop(target_col).to_dict()
                    
                    scenarios.append({
                        'question_id': len(scenarios) + 1,
                        'scenario_a': scenario_a,
                        'scenario_b': scenario_b,
                        'difficulty': 'medium'
                    })
                else:
                    break
        
        # If we don't have enough scenarios, generate random pairs
        if len(scenarios) < n_pairs and len(sample_data) >= 2:
            remaining = n_pairs - len(scenarios)
            print(f"⚠️ Only generated {len(scenarios)} curated scenarios, filling remaining {remaining} with random pairs")
            
            for _ in range(remaining):
                if len(sample_data) >= 2:
                    pair = sample_data.sample(n=2)
                    scenario_a = pair.iloc[0].drop(target_col).to_dict()
                    scenario_b = pair.iloc[1].drop(target_col).to_dict()
                    
                    scenarios.append({
                        'question_id': len(scenarios) + 1,
                        'scenario_a': scenario_a,
                        'scenario_b': scenario_b,
                        'difficulty': 'medium'
                    })
    
    except Exception as e:
        print(f"Error during scenario generation: {str(e)}")
        raise
    
    # Shuffle scenarios
    np.random.shuffle(scenarios)
    
    # Renumber questions
    for i, scenario in enumerate(scenarios, 1):
        scenario['question_id'] = i
    
    print(f"✓ Created {len(scenarios)} scenario pairs")
    
    return scenarios[:n_pairs]
