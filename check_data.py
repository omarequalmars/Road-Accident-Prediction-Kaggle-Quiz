"""Quick script to check sample data format"""
import pandas as pd
from pathlib import Path

# Check if file exists
sample_path = Path("data/sample_data.csv")
if not sample_path.exists():
    print("❌ data/sample_data.csv not found!")
    print("\nRun: python train_pipeline.py")
    exit(1)

# Load and inspect
df = pd.read_csv(sample_path)

print("="*60)
print("Sample Data Inspection")
print("="*60)
print(f"\nShape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst 3 rows:")
print(df.head(3))

print(f"\nData types:")
print(df.dtypes)

print(f"\nNumeric columns in [0, 1] range:")
for col in df.columns:
    if df[col].dtype in ['float64', 'float32']:
        if df[col].min() >= 0 and df[col].max() <= 1:
            print(f"  ✓ {col}: [{df[col].min():.3f}, {df[col].max():.3f}]")

print("\n" + "="*60)
