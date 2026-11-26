"""
Clean the Kaggle Alzheimer's Disease dataset.
Dataset: https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset

Usage:
    python clean_alzheimers.py                      # expects alzheimers_disease_data.csv next to the script
    python clean_alzheimers.py path/to/input.csv    # or pass a path
Output:
    cleaned_dataset_predictions.csv
"""
import sys
import pandas as pd

INPUT = sys.argv[1] if len(sys.argv) > 1 else "alzheimers_disease_data.csv"
OUTPUT = "cleaned_dataset_predictions.csv"

df = pd.read_csv(INPUT)
print(f"Loaded {INPUT}: {df.shape[0]} rows x {df.shape[1]} columns")

# ---- 1. Tidy column names and text values ---------------------------------
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# ---- 2. Nulls --------------------------------------------------------------
nulls = df.isnull().sum()
print("\nNull counts per column (only columns with nulls):")
print(nulls[nulls > 0] if nulls.any() else "  none")

# Drop rows with no target label; there is nothing to learn from them
if "Diagnosis" in df.columns:
    before = len(df)
    df = df.dropna(subset=["Diagnosis"])
    print(f"Dropped {before - len(df)} rows with missing Diagnosis")

# Fill remaining nulls: median for numeric, mode for text
for col in df.columns:
    if df[col].isnull().any():
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0])

# ---- 3. Duplicates ---------------------------------------------------------
full_dups = df.duplicated().sum()
print(f"\nFully duplicated rows: {full_dups}")
df = df.drop_duplicates()

if "PatientID" in df.columns:
    id_dups = df["PatientID"].duplicated().sum()
    print(f"Duplicate PatientIDs (after removing full duplicates): {id_dups}")
    df = df.drop_duplicates(subset="PatientID", keep="first")

# ---- 4. Drop columns that are not useful for prediction --------------------
# PatientID is just an identifier; DoctorInCharge is a placeholder column in this dataset
df = df.drop(columns=[c for c in ["PatientID", "DoctorInCharge"] if c in df.columns])

# ---- 5. Save ---------------------------------------------------------------
df = df.reset_index(drop=True)
df.to_csv(OUTPUT, index=False)
print(f"\nSaved {OUTPUT}: {df.shape[0]} rows x {df.shape[1]} columns")
print("Remaining nulls:", int(df.isnull().sum().sum()))
