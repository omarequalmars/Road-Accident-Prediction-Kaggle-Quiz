"""
Setup script to verify all required files exist before running the app.
Run this before first launch: python setup.py
"""

import os
from pathlib import Path

def check_file_exists(filepath: str, required: bool = True):
    """Check if a file exists and print status"""
    exists = Path(filepath).exists()
    status = "✓" if exists else ("✗ REQUIRED" if required else "⚠ Optional")
    print(f"{status} {filepath}")
    return exists

def check_directory_exists(dirpath: str):
    """Check if a directory exists, create if not"""
    path = Path(dirpath)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dirpath}")
    else:
        print(f"✓ {dirpath}")
    return True

print("=" * 60)
print("Road Accident Risk Dashboard - Setup Check")
print("=" * 60)

print("\n📁 Checking directories...")
check_directory_exists("models")
check_directory_exists("data")
check_directory_exists("utils")
check_directory_exists(".streamlit")

print("\n📄 Checking required files...")
all_required = True

# Required files
all_required &= check_file_exists("app.py", required=True)
all_required &= check_file_exists("requirements.txt", required=True)
all_required &= check_file_exists("models/accident_risk_pipeline.joblib", required=True)
all_required &= check_file_exists("data/sample_data.csv", required=True)

# Utils
all_required &= check_file_exists("utils/model_loader.py", required=True)
all_required &= check_file_exists("utils/prediction.py", required=True)
all_required &= check_file_exists("utils/visualization.py", required=True)
all_required &= check_file_exists("utils/llm_explanation.py", required=True)
all_required &= check_file_exists("utils/quiz_data.py", required=True)

# Optional files
check_file_exists("models/model_metadata.json", required=False)
check_file_exists("data/quiz_scenarios.json", required=False)
check_file_exists(".streamlit/secrets.toml", required=False)

print("\n🔑 Checking API configuration...")
secrets_exists = Path(".streamlit/secrets.toml").exists()
if secrets_exists:
    print("✓ .streamlit/secrets.toml found")
    print("  Make sure it contains: OPENROUTER_API_KEY")
else:
    print("⚠ .streamlit/secrets.toml NOT FOUND")
    print("  Create it with:")
    print('  OPENROUTER_API_KEY = "sk-or-v1-your-key-here"')
    print("  Get your key at: https://openrouter.ai/keys")

print("\n" + "=" * 60)
if all_required:
    print("✅ All required files present - ready to run!")
    print("\nRun the app with:")
    print("  streamlit run app.py")
else:
    print("❌ Missing required files - please check above")
print("=" * 60)
