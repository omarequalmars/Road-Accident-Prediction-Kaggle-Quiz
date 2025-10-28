"""
Standalone Pipeline Training Script for Accident Risk Model

This script trains the LightGBM model with proper module structure,
ensuring pickle compatibility when loading in Streamlit or other contexts.

Technical Improvements:
- Functions imported from pipeline_functions module (not __main__)
- Eliminates "Can't get attribute" pickle errors
- Reproducible training with fixed random seed
- Saves pipeline, metadata, and sample data

Usage:
    python train_pipeline.py

Output:
    - models/accident_risk_pipeline.joblib
    - models/model_metadata.json
    - data/sample_data.csv

References:
- Sklearn Pipeline: https://scikit-learn.org/stable/modules/compose.html
- Joblib persistence: https://joblib.readthedocs.io/en/latest/persistence.html
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.model_selection import cross_val_score
import lightgbm as lgb
import json
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import pipeline functions from module (NOT __main__)
import pipeline_functions

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# =====================================================================
# STEP 1: Load Raw Data
# =====================================================================
print("="*70)
print("STEP 1: Loading Raw Training Data")
print("="*70)

try:
    train_data = pd.read_csv(r'data\train.csv')
    test_data = pd.read_csv(r'data\test.csv')
except FileNotFoundError:
    print("❌ Error: Data files not found!")
    print("Expected files:")
    print("  - data\train.csv")
    print("  - data\test.csv")
    sys.exit(1)

# Identify target column (column present in train but not test)
target_col = [col for col in train_data.columns if col not in test_data.columns][0]
print(f"Target column: {target_col}")

# Separate features and target
X_raw = train_data.drop(columns=[target_col])
y = train_data[target_col]

print(f"Training samples: {len(X_raw):,}")
print(f"Features: {len(X_raw.columns)}")
print(f"Target range: [{y.min():.3f}, {y.max():.3f}]")
print(f"Feature names: {X_raw.columns.tolist()}\n")

# =====================================================================
# STEP 2: Build Pipeline with Module Functions
# =====================================================================
print("="*70)
print("STEP 2: Building sklearn Pipeline")
print("="*70)

# Define column groups
cat_features = ['road_type', 'lighting', 'weather', 'time_of_day']
interaction_features = ['weather_time', 'road_lighting']  # Created by preprocessor

print(f"Categorical features: {cat_features}")
print(f"Interaction features (to be created): {interaction_features}")

# Create preprocessing steps using MODULE functions
# CRITICAL: Functions from pipeline_functions module, not __main__
interaction_transformer = FunctionTransformer(
    pipeline_functions.create_interaction_features,
    validate=False
)

boolean_transformer = FunctionTransformer(
    pipeline_functions.convert_boolean_features,
    validate=False
)

id_dropper = FunctionTransformer(
    pipeline_functions.drop_id_column,
    validate=False
)

# ColumnTransformer for one-hot encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(
            drop='first',           # Avoid multicollinearity
            handle_unknown='ignore', # Handle unseen categories in test set
            sparse_output=False,    # Return dense array
            dtype=np.int8           # Memory efficient
        ), cat_features + interaction_features)
    ],
    remainder='passthrough',  # Keep numeric and boolean features
    verbose_feature_names_out=False
)

# Complete pipeline: interactions → boolean conversion → drop id → one-hot → model
pipeline = Pipeline([
    ('interactions', interaction_transformer),
    ('boolean_conversion', boolean_transformer),
    ('drop_id', id_dropper),
    ('preprocessor', preprocessor),
    ('model', lgb.LGBMRegressor(
        objective='regression',
        metric='rmse',
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        min_child_samples=20,
        random_state=RANDOM_STATE,
        verbose=-1,
        force_row_wise=True  # Suppress warnings
    ))
])

print("\n✓ Pipeline created with module functions:")
print(pipeline)
print()

# =====================================================================
# STEP 3: Cross-Validation
# =====================================================================
print("="*70)
print("STEP 3: 5-Fold Cross-Validation")
print("="*70)

cv_scores = cross_val_score(
    pipeline,
    X_raw,
    y,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

cv_rmse = -cv_scores  # Convert negative RMSE to positive
print(f"\n{'='*70}")
print("Cross-Validation Results:")
print(f"{'='*70}")
print(f"RMSE per fold: {cv_rmse}")
print(f"Mean RMSE:     {cv_rmse.mean():.6f}")
print(f"Std RMSE:      {cv_rmse.std():.6f}")
print(f"Min RMSE:      {cv_rmse.min():.6f}")
print(f"Max RMSE:      {cv_rmse.max():.6f}")

# =====================================================================
# STEP 4: Train on Full Dataset
# =====================================================================
print(f"\n{'='*70}")
print("STEP 4: Training on Full Dataset")
print(f"{'='*70}")

pipeline.fit(X_raw, y)
print("✓ Training complete")

# Get feature names after preprocessing
try:
    if hasattr(pipeline.named_steps['preprocessor'], 'get_feature_names_out'):
        final_features = pipeline.named_steps['preprocessor'].get_feature_names_out()
        print(f"Final feature count: {len(final_features)}")
except:
    print("Could not retrieve final feature names")

# =====================================================================
# STEP 5: Validate on Test Data
# =====================================================================
print(f"\n{'='*70}")
print("STEP 5: Validating on Test Data")
print(f"{'='*70}")

X_test_raw = test_data.copy()
test_predictions = pipeline.predict(X_test_raw)

print(f"Test predictions generated: {len(test_predictions):,}")
print(f"Prediction range: [{test_predictions.min():.4f}, {test_predictions.max():.4f}]")
print(f"Prediction mean:  {test_predictions.mean():.4f}")
print(f"Prediction std:   {test_predictions.std():.4f}")

# =====================================================================
# STEP 6: Save Pipeline and Metadata
# =====================================================================
print(f"\n{'='*70}")
print("STEP 6: Saving Pipeline and Metadata")
print(f"{'='*70}")

# Create directories
Path("models").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# Save complete pipeline
pipeline_path = 'models/accident_risk_pipeline.joblib'
joblib.dump(pipeline, pipeline_path)
print(f"✓ Pipeline saved to: {pipeline_path}")

# Check file size
import os
pipeline_size_mb = os.path.getsize(pipeline_path) / (1024**2)
print(f"  File size: {pipeline_size_mb:.2f} MB")

if pipeline_size_mb > 100:
    print("  ⚠️ Warning: File size exceeds 100MB (GitHub limit)")

# Save metadata
metadata = {
    'model_type': 'LightGBM Regressor',
    'cv_rmse_mean': float(cv_rmse.mean()),
    'cv_rmse_std': float(cv_rmse.std()),
    'cv_rmse_min': float(cv_rmse.min()),
    'cv_rmse_max': float(cv_rmse.max()),
    'n_features': X_raw.shape[1],
    'feature_names': X_raw.columns.tolist(),
    'target_name': target_col,
    'training_samples': len(X_raw),
    'random_state': RANDOM_STATE,
    'categorical_features': cat_features,
    'interaction_features': interaction_features,
    'lightgbm_params': {
        'n_estimators': 500,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 20
    }
}

with open('models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Metadata saved to: models/model_metadata.json")

# Save sample data for dashboard
sample_size = min(50, len(X_raw))  # Save 50 samples or all if less
sample_indices = np.random.choice(len(X_raw), size=sample_size, replace=False)
sample_data = X_raw.iloc[sample_indices].copy()
sample_data[target_col] = y.iloc[sample_indices].values
sample_data.to_csv('data/sample_data.csv', index=False)
print(f"✓ Sample data saved to: data/sample_data.csv ({sample_size} samples)")

# =====================================================================
# STEP 7: Test Pipeline Loading (Simulates Streamlit)
# =====================================================================
print(f"\n{'='*70}")
print("STEP 7: Testing Pipeline Reload")
print(f"{'='*70}")

# Simulate loading in a different context (like Streamlit will)
# Import functions into __main__ namespace (this is what Streamlit needs)
sys.modules['__main__'].create_interaction_features = pipeline_functions.create_interaction_features
sys.modules['__main__'].convert_boolean_features = pipeline_functions.convert_boolean_features
sys.modules['__main__'].drop_id_column = pipeline_functions.drop_id_column

# Load pipeline
loaded_pipeline = joblib.load(pipeline_path)
print("✓ Pipeline loaded successfully")

# Test prediction
test_sample = X_raw.iloc[0:1].copy()
original_pred = pipeline.predict(test_sample)[0]
loaded_pred = loaded_pipeline.predict(test_sample)[0]

print(f"\nPrediction comparison:")
print(f"  Original pipeline: {original_pred:.6f}")
print(f"  Loaded pipeline:   {loaded_pred:.6f}")
print(f"  Difference:        {abs(original_pred - loaded_pred):.10f}")

assert np.isclose(original_pred, loaded_pred), "❌ Predictions don't match!"
print("  ✓ Predictions match perfectly")

# =====================================================================
# COMPLETION
# =====================================================================
print(f"\n{'='*70}")
print("🎉 PIPELINE TRAINING COMPLETE")
print(f"{'='*70}")
print("\n✅ Files created:")
print(f"   1. {pipeline_path} ({pipeline_size_mb:.2f} MB)")
print(f"   2. models/model_metadata.json")
print(f"   3. data/sample_data.csv")
print("\n📊 Model Performance:")
print(f"   CV RMSE: {cv_rmse.mean():.6f} ± {cv_rmse.std():.6f}")
print("\n🚀 Next Steps:")
print("   1. Run: streamlit run app.py")
print("   2. Test the dashboard locally")
print("   3. Deploy to Streamlit Community Cloud")
print(f"{'='*70}\n")
