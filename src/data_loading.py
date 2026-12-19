import os
import pandas as pd
import numpy as np

# ==========================================
# 1. BASE DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# ==========================================
# 2. DATA PATH
# ==========================================

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "Reviews.csv"
)

# ==========================================
# 3. OUTPUT DIRECTORY
# ==========================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 4. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

# ==========================================
# 5. DATASET OVERVIEW
# ==========================================

print("=" * 70)
print("CUSTOMER REVIEW SENTIMENT ANALYSIS")
print("=" * 70)

print("\n1. DATASET LOADED SUCCESSFULLY!")

print("\n2. DATASET SHAPE:")
print(df.shape)

print("\n3. NUMBER OF ROWS:")
print(df.shape[0])

print("\n4. NUMBER OF COLUMNS:")
print(df.shape[1])

print("\n5. FIRST FIVE ROWS:")
print(df.head())

print("\n6. LAST FIVE ROWS:")
print(df.tail())

print("\n7. COLUMN NAMES:")
print(df.columns.tolist())

print("\n8. DATASET INFORMATION:")
df.info()

print("\n9. DATA TYPES:")
print(df.dtypes)

print("\n10. MISSING VALUES:")
print(df.isnull().sum())

print("\n11. TOTAL MISSING VALUES:")
print(df.isnull().sum().sum())

print("\n12. DUPLICATE ROWS:")
print(df.duplicated().sum())

print("\n13. STATISTICAL SUMMARY:")
print(df.describe())

print("\n14. MEMORY USAGE:")
print(df.memory_usage(deep=True).sum() / (1024 ** 2), "MB")

# ==========================================
# 6. SAVE DATASET INFORMATION
# ==========================================

report_path = os.path.join(
    OUTPUT_DIR,
    "dataset_information.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("CUSTOMER REVIEW SENTIMENT ANALYSIS\n")
    file.write("=" * 60 + "\n")

    file.write(f"\nDataset Shape: {df.shape}\n")

    file.write("\nColumn Names:\n")
    file.write(str(df.columns.tolist()))

    file.write("\n\nMissing Values:\n")
    file.write(str(df.isnull().sum()))

    file.write("\n\nDuplicate Rows:\n")
    file.write(str(df.duplicated().sum()))

print("\n15. DATASET REPORT SAVED SUCCESSFULLY!")

print("\n" + "=" * 70)
print("DATA LOADING COMPLETED SUCCESSFULLY!")
print("=" * 70)


