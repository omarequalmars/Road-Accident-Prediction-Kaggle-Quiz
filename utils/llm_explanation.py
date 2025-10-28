"""
LLM Explanation Generation via OpenRouter API

Technical Design:
- Use NVIDIA Nemotron Nano 12B VL (free tier) via OpenRouter
- Generate natural language explanations comparing two scenarios
- Incorporate SHAP values to explain feature contributions

References:
- OpenRouter API: https://openrouter.ai/docs
- OpenAI Python client: https://github.com/openai/openai-python
"""

import streamlit as st
from openai import OpenAI
from typing import Dict, List, Tuple


def initialize_openrouter_client():
    """
    Initialize OpenRouter client with API key from Streamlit secrets.
    
    Secrets Configuration (.streamlit/secrets.toml):
    ```
    OPENROUTER_API_KEY = "sk-or-v1-..."
    ```
    
    Returns:
        OpenAI client configured for OpenRouter
    """
    try:
        api_key = st.secrets["OPENROUTER_API_KEY"]
    except KeyError:
        st.error("❌ OPENROUTER_API_KEY not found in secrets!")
        st.info("Add your API key to `.streamlit/secrets.toml`")
        st.stop()
    
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )
    
    return client


def format_shap_features(shap_values: Dict, n_top: int = 5) -> str:
    """
    Format top SHAP features as text for LLM prompt.
    
    Args:
        shap_values: Dictionary from get_shap_values()
        n_top: Number of top features to include
        
    Returns:
        Formatted string describing SHAP contributions
    """
    shap_array = shap_values['shap_values']
    feature_names = shap_values['feature_names']
    
    # Get top features by absolute value
    abs_shap = abs(shap_array)
    top_indices = abs_shap.argsort()[-n_top:][::-1]
    
    lines = []
    for idx in top_indices:
        feature = feature_names[idx]
        value = shap_array[idx]
        direction = "increases" if value > 0 else "decreases"
        lines.append(f"  - {feature}: {direction} risk by {abs(value):.3f}")
    
    return "\n".join(lines)


def create_comparison_prompt(
    scenario_a: Dict,
    scenario_b: Dict,
    pred_a: float,
    pred_b: float,
    shap_a: Dict,
    shap_b: Dict,
    user_choice: str,
    correct_answer: str
) -> str:
    """
    Create detailed prompt for LLM explanation.
    
    Args:
        scenario_a: Feature dict for scenario A
        scenario_b: Feature dict for scenario B
        pred_a: Model prediction for A
        pred_b: Model prediction for B
        shap_a: SHAP analysis for A
        shap_b: SHAP analysis for B
        user_choice: User's answer ('A', 'B', or 'equal')
        correct_answer: Correct answer ('A', 'B', or 'equal')
        
    Returns:
        Formatted prompt string
    """
    # Format scenarios (show raw features only)
    scenario_a_text = "\n".join([f"  - {k}: {v}" for k, v in scenario_a.items() if k != 'id'])
    scenario_b_text = "\n".join([f"  - {k}: {v}" for k, v in scenario_b.items() if k != 'id'])
    
    # Format SHAP values
    shap_a_text = format_shap_features(shap_a, n_top=5)
    shap_b_text = format_shap_features(shap_b, n_top=5)
    
    # Determine if user was correct
    user_correct = user_choice.lower() == correct_answer.lower()
    
    prompt = f"""You are an expert road safety analyst explaining machine learning predictions to help people understand accident risk factors.

**SCENARIO A:**
{scenario_a_text}

**Model Prediction for A:** {pred_a:.2f}
**Top Contributing Factors (SHAP values):**
{shap_a_text}

**SCENARIO B:**
{scenario_b_text}

**Model Prediction for B:** {pred_b:.2f}
**Top Contributing Factors (SHAP values):**
{shap_b_text}

**User's Answer:** The user predicted that Scenario {user_choice.upper()} is riskier.
**Correct Answer:** Scenario {correct_answer.upper()} is actually riskier.
**User was:** {"CORRECT ✓" if user_correct else "INCORRECT ✗"}

**Your Task:**
Provide a clear, educational explanation in 3-4 sentences that:
1. Explains WHY Scenario {correct_answer.upper()} has {"higher" if correct_answer != "equal" else "similar"} risk based on the SHAP values
2. Highlights the KEY DIFFERENTIATING FACTORS between the two scenarios
3. If the user was WRONG, gently explain what they might have missed (the subtle factors from SHAP analysis)
4. If the user was CORRECT, reinforce their good intuition about the risk factors

Use simple, conversational language. Focus on the SHAP contributions to explain the model's reasoning. Be encouraging and educational.

Don't refer to SHAP values explicitly, instead use an intuitive explanation referring to the factors/predictors themselves 
"""

    return prompt


def generate_explanation(
    scenario_a: Dict,
    scenario_b: Dict,
    pred_a: float,
    pred_b: float,
    shap_a: Dict,
    shap_b: Dict,
    user_choice: str,
    correct_answer: str,
    model: str = "meta-llama/llama-3.3-8b-instruct:free"
) -> str:
    """
    Generate natural language explanation using LLM.
    
    Args:
        scenario_a: Feature dict for scenario A
        scenario_b: Feature dict for scenario B
        pred_a: Model prediction for A
        pred_b: Model prediction for B
        shap_a: SHAP analysis for A
        shap_b: SHAP analysis for B
        user_choice: User's answer
        correct_answer: Correct answer
        model: OpenRouter model identifier
        
    Returns:
        Generated explanation text
    """
    # Initialize client
    client = initialize_openrouter_client()
    
    # Create prompt
    prompt = create_comparison_prompt(
        scenario_a, scenario_b,
        pred_a, pred_b,
        shap_a, shap_b,
        user_choice, correct_answer
    )
    
    try:
        # Call API
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful road safety expert who explains machine learning predictions in simple terms."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.0,
            max_tokens=300
        )
        
        explanation = response.choices[0].message.content.strip()
        return explanation
        
    except Exception as e:
        st.error(f"❌ Error calling LLM: {str(e)}")
        return f"Error generating explanation. Please check your API key and try again."


def generate_simple_explanation(pred_a: float, pred_b: float, correct_answer: str) -> str:
    """
    Fallback explanation if LLM API fails.
    
    Args:
        pred_a: Prediction for scenario A
        pred_b: Prediction for scenario B
        correct_answer: Correct answer
        
    Returns:
        Simple text explanation
    """
    if correct_answer == 'equal':
        return f"Both scenarios have similar risk levels (A: {pred_a:.2f}, B: {pred_b:.2f}). The model predicts nearly identical accident probabilities."
    elif correct_answer == 'A':
        diff = pred_a - pred_b
        return f"Scenario A has higher risk ({pred_a:.2f}) compared to Scenario B ({pred_b:.2f}), with a difference of {diff:.2f}. Check the SHAP plots above to see which features contribute most to this difference."
    else:
        diff = pred_b - pred_a
        return f"Scenario B has higher risk ({pred_b:.2f}) compared to Scenario A ({pred_a:.2f}), with a difference of {diff:.2f}. Check the SHAP plots above to see which features contribute most to this difference."
