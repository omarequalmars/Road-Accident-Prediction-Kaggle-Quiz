"""
Road Accident Risk Predictor - Interactive Quiz Dashboard

Technical Architecture:
- Single-page Streamlit app with comparative quiz format
- User compares two scenarios and predicts which is riskier
- SHAP explanations + LLM-generated feedback
- Session state management for quiz progression

References:
- Streamlit session state: https://docs.streamlit.io/develop/concepts/architecture/session-state
- Educational ML: Chris Deotte's interpretability approach
"""

import streamlit as st
import pandas as pd
from utils import model_loader, prediction, visualization, llm_explanation, quiz_data

# =====================================================================
# PAGE CONFIGURATION
# =====================================================================
st.set_page_config(
    page_title="Road Accident Risk Quiz",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
    .scenario-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .correct-badge {
        background-color: #d4edda;
        color: #155724;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
    }
    .incorrect-badge {
        background-color: #f8d7da;
        color: #721c24;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# =====================================================================
# LOAD RESOURCES (CACHED)
# =====================================================================
@st.cache_resource
def load_all_resources():
    """Load pipeline, explainer, metadata once at startup"""
    pipeline = model_loader.load_pipeline()
    explainer = model_loader.load_shap_explainer(pipeline)
    metadata = model_loader.load_metadata()
    sample_data = model_loader.load_sample_data()
    return pipeline, explainer, metadata, sample_data

# Load resources
with st.spinner("🔧 Loading model and data..."):
    pipeline, explainer, metadata, sample_data = load_all_resources()

# =====================================================================
# SESSION STATE INITIALIZATION
# =====================================================================
if 'question_num' not in st.session_state:
    st.session_state.question_num = 0
    st.session_state.score = 0
    st.session_state.answered = False
    st.session_state.user_choice = None
    st.session_state.quiz_complete = False
    st.session_state.total_questions = 10
    st.session_state.answers = []  # Track all answers to prevent double-counting
    
    # Generate quiz scenarios with error handling
    if len(sample_data) > 0:
        try:
            st.session_state.quiz_scenarios = quiz_data.create_curated_scenarios(
                sample_data, 
                n_pairs=st.session_state.total_questions
            )
            
            # Verify scenarios were created
            if not st.session_state.quiz_scenarios or len(st.session_state.quiz_scenarios) == 0:
                st.error("❌ Failed to generate quiz scenarios!")
                st.info("Check that sample_data.csv contains the 'accident_risk' column.")
                st.stop()
            
            print(f"✓ Generated {len(st.session_state.quiz_scenarios)} quiz scenarios")
            
        except Exception as e:
            st.error(f"❌ Error generating quiz scenarios: {str(e)}")
            st.info("Make sure data/sample_data.csv exists and has the correct format.")
            st.stop()
    else:
        st.error("❌ No sample data available for quiz generation!")
        st.info("""
        **Solution:**
        1. Make sure `data/sample_data.csv` exists
        2. Run `python train_pipeline.py` to generate sample data
        3. Restart the app
        """)
        st.stop()

# =====================================================================
# TITLE AND HEADER
# =====================================================================
st.title("🚗 Road Accident Risk Predictor")
st.markdown("### 🎯 **Which Scenario is Riskier?**")

# Show progress - FIXED: Use length of answers list instead of question_num
progress_col1, progress_col2, progress_col3 = st.columns([2, 1, 1])
with progress_col1:
    st.progress(
        st.session_state.question_num / st.session_state.total_questions,
        text=f"Question {st.session_state.question_num + 1} of {st.session_state.total_questions}"
    )
with progress_col2:
    # FIXED: Display based on answered questions count
    answered_count = len(st.session_state.answers)
    st.metric("Score", f"{st.session_state.score}/{answered_count}" if answered_count > 0 else "0/0")
with progress_col3:
    # FIXED: Calculate accuracy from answered questions count
    if len(st.session_state.answers) > 0:
        accuracy = (st.session_state.score / len(st.session_state.answers)) * 100
        st.metric("Accuracy", f"{accuracy:.0f}%")
    else:
        st.metric("Accuracy", "0%")

st.divider()

# =====================================================================
# QUIZ LOGIC
# =====================================================================
if not st.session_state.quiz_complete:
    
    # Get current question
    current_scenario = st.session_state.quiz_scenarios[st.session_state.question_num]
    scenario_a = current_scenario['scenario_a']
    scenario_b = current_scenario['scenario_b']
    
    # ===============================================================
    # DISPLAY SCENARIOS SIDE-BY-SIDE
    # ===============================================================
    if not st.session_state.answered:
        st.markdown("#### 👀 Compare these two scenarios:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🅰️ Scenario A")
            with st.container(border=True):
                visualization.create_feature_card(scenario_a)
        
        with col2:
            st.markdown("### 🅱️ Scenario B")
            with st.container(border=True):
                visualization.create_feature_card(scenario_b)
        
        st.divider()
        
        # ===============================================================
        # USER INPUT BUTTONS
        # ===============================================================
        st.markdown("#### 🤔 Which scenario has **higher accident risk**?")
        
        button_col1, button_col2, button_col3 = st.columns([1, 1, 1])
        
        with button_col1:
            if st.button("🅰️ **Scenario A is Riskier**", use_container_width=True, type="primary"):
                st.session_state.user_choice = 'A'
                st.session_state.answered = True
                st.rerun()
        
        with button_col2:
            if st.button("🅱️ **Scenario B is Riskier**", use_container_width=True, type="primary"):
                st.session_state.user_choice = 'B'
                st.session_state.answered = True
                st.rerun()
        
        with button_col3:
            if st.button("⚖️ **Equal Risk**", use_container_width=True):
                st.session_state.user_choice = 'equal'
                st.session_state.answered = True
                st.rerun()
    
    # ===============================================================
    # RESULTS SCREEN (After user answers)
    # ===============================================================
    else:
        # Get predictions and SHAP values
        with st.spinner("🔍 Analyzing scenarios..."):
            results = prediction.compare_scenarios(
                scenario_a, scenario_b, pipeline, explainer
            )
        
        # Check if user was correct
        user_correct = prediction.check_user_answer(
            st.session_state.user_choice,
            results['correct_answer']
        )
        
        # ===============================================================
        # SCORE UPDATE - Only record answer once per question
        # ===============================================================
        current_q = st.session_state.question_num
        
        # Check if we've already recorded this answer
        already_answered = any(ans['question_num'] == current_q for ans in st.session_state.answers)
        
        if not already_answered:
            # New answer - record it
            st.session_state.answers.append({
                'question_num': current_q,
                'user_choice': st.session_state.user_choice,
                'correct_answer': results['correct_answer'],
                'correct': user_correct
            })
            
            # Recalculate score from answers list (prevents double-counting)
            st.session_state.score = sum(1 for ans in st.session_state.answers if ans['correct'])
        
        # ===============================================================
        # CORRECTNESS FEEDBACK
        # ===============================================================
        if user_correct:
            st.success("✅ **CORRECT!** Great intuition!")
        else:
            st.error(f"❌ **INCORRECT** - The correct answer was: Scenario {results['correct_answer'].upper()}")
        
        # Show predictions
        st.markdown("### 📊 Model Predictions")
        
        pred_col1, pred_col2, pred_col3 = st.columns(3)
        
        with pred_col1:
            risk_label_a, color_a = prediction.format_prediction_text(results['pred_a'])
            st.metric(
                "🅰️ Scenario A",
                f"{results['pred_a']:.3f}",
                delta=risk_label_a,
                delta_color="inverse"
            )
        
        with pred_col2:
            risk_label_b, color_b = prediction.format_prediction_text(results['pred_b'])
            st.metric(
                "🅱️ Scenario B",
                f"{results['pred_b']:.3f}",
                delta=risk_label_b,
                delta_color="inverse"
            )
        
        with pred_col3:
            st.metric(
                "Difference",
                f"{results['difference']:.3f}",
                delta="Significant" if results['difference'] > 0.15 else "Moderate"
            )
        
        st.divider()
        
        # ===============================================================
        # SHAP EXPLANATIONS (Side-by-side)
        # ===============================================================
        st.markdown("### 🔬 **Why did the model make these predictions?**")
        st.markdown("SHAP values show how each feature contributes to the risk score:")
        
        shap_col1, shap_col2 = st.columns(2)
        
        with shap_col1:
            st.markdown("#### 🅰️ Scenario A Breakdown")
            with st.spinner("Generating SHAP plot..."):
                fig_a = visualization.plot_shap_waterfall(
                    results['shap_a']['shap_values'],
                    results['shap_a']['feature_names'],
                    results['shap_a']['feature_values'],
                    results['expected_value'],
                    max_display=8
                )
                st.pyplot(fig_a)
        
        with shap_col2:
            st.markdown("#### 🅱️ Scenario B Breakdown")
            with st.spinner("Generating SHAP plot..."):
                fig_b = visualization.plot_shap_waterfall(
                    results['shap_b']['shap_values'],
                    results['shap_b']['feature_names'],
                    results['shap_b']['feature_values'],
                    results['expected_value'],
                    max_display=8
                )
                st.pyplot(fig_b)
        
        st.divider()
        
        # ===============================================================
        # LLM EXPLANATION
        # ===============================================================
        st.markdown("### 🤖 **AI Explanation**")
        
        with st.spinner("🧠 AI is analyzing the differences..."):
            try:
                explanation = llm_explanation.generate_explanation(
                    scenario_a, scenario_b,
                    results['pred_a'], results['pred_b'],
                    results['shap_a'], results['shap_b'],
                    st.session_state.user_choice,
                    results['correct_answer']
                )
            except Exception as e:
                st.warning(f"⚠️ LLM explanation unavailable: {str(e)}")
                explanation = llm_explanation.generate_simple_explanation(
                    results['pred_a'], results['pred_b'], results['correct_answer']
                )
        
        st.info(explanation)
        
        st.divider()
        
        # ===============================================================
        # NAVIGATION BUTTONS
        # ===============================================================
        if st.session_state.question_num < st.session_state.total_questions - 1:
            if st.button("➡️ **Next Question**", use_container_width=True, type="primary"):
                st.session_state.question_num += 1
                st.session_state.answered = False
                st.session_state.user_choice = None
                st.rerun()
        else:
            if st.button("🏁 **Finish Quiz**", use_container_width=True, type="primary"):
                st.session_state.quiz_complete = True
                st.rerun()

# =====================================================================
# QUIZ COMPLETE SCREEN
# =====================================================================
else:
    st.balloons()
    
    st.markdown("# 🎓 Quiz Complete!")
    
    final_score = st.session_state.score
    total_questions = st.session_state.total_questions
    accuracy = (final_score / total_questions) * 100
    
    # Results summary
    result_col1, result_col2, result_col3 = st.columns(3)
    
    with result_col1:
        st.metric("Final Score", f"{final_score}/{total_questions}")
    
    with result_col2:
        st.metric("Accuracy", f"{accuracy:.0f}%")
    
    with result_col3:
        if accuracy >= 80:
            grade = "🏆 Excellent"
        elif accuracy >= 60:
            grade = "👍 Good"
        elif accuracy >= 40:
            grade = "📚 Keep Learning"
        else:
            grade = "💪 Try Again"
        st.metric("Grade", grade)
    
    st.divider()
    
    # Feedback
    st.markdown("### 📈 Your Performance")
    
    if accuracy >= 80:
        st.success("🌟 **Outstanding!** You have excellent intuition about road accident risk factors. You correctly identified the subtle differences in risk between scenarios.")
    elif accuracy >= 60:
        st.info("👏 **Well done!** You have a good understanding of road safety factors. Review the SHAP explanations to improve your intuition about feature importance.")
    elif accuracy >= 40:
        st.warning("📖 **Good effort!** Keep learning about how different factors affect accident risk. Pay attention to the SHAP values to understand feature contributions.")
    else:
        st.error("💪 **Keep practicing!** Understanding accident risk factors takes time. Review the explanations carefully and try again to improve your score.")
    
    st.divider()
    
    # Model info
    with st.expander("ℹ️ About the Model"):
        st.markdown(f"""
        **Model Type:** LightGBM Gradient Boosting Regressor
        
        **Performance:**
        - Cross-Validation RMSE: {metadata.get('cv_rmse_mean', 'N/A'):.6f}
        - Training Samples: {metadata.get('training_samples', 'N/A'):,}
        - Features: {metadata.get('n_features', 'N/A')}
        
        **Explainability:**
        - SHAP (SHapley Additive exPlanations) values show each feature's contribution
        - Positive values (red) increase risk
        - Negative values (blue) decrease risk
        
        **AI Assistant:**
        - Powered by NVIDIA Nemotron Nano 12B via OpenRouter
        - Generates natural language explanations from SHAP values
        """)
    
    # Restart button
    st.divider()
    
    if st.button("🔄 **Restart Quiz**", use_container_width=True, type="primary"):
        # Reset session state
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# =====================================================================
# SIDEBAR (Optional Info)
# =====================================================================
with st.sidebar:
    st.markdown("### 🚗 About This App")
    st.markdown("""
    This interactive quiz tests your ability to identify high-risk road scenarios.
    
    **How it works:**
    1. Compare two scenarios
    2. Predict which has higher risk
    3. See model predictions + explanations
    4. Learn from SHAP values
    
    **Built with:**
    - LightGBM (predictions)
    - SHAP (explanations)
    - NVIDIA Nemotron Nano (AI feedback)
    - Streamlit (interface)
    """)
    
    st.divider()
    
    st.markdown("### 📊 Model Info")
    if metadata:
        st.metric("CV RMSE", f"{metadata.get('cv_rmse_mean', 0):.4f}")
        st.metric("Training Samples", f"{metadata.get('training_samples', 0):,}")
