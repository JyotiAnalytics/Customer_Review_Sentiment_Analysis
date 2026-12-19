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
# 2. DATA PATHS
# ==========================================

RAW_PATH = os.path.join(
    BASE_DIR, "data", "raw", "Reviews.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================
# 3. LOAD DATASET
# ==========================================

if not os.path.exists(RAW_PATH):
    raise FileNotFoundError("Reviews.csv not found!")

df = pd.read_csv(RAW_PATH)

print("=" * 60)
print("ADVANCED DATA CLEANING")
print("=" * 60)

print("\nOriginal Dataset Shape:", df.shape)

# ==========================================
# 4. REMOVE DUPLICATES
# ==========================================

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates()

print("\nDuplicates Removed:", duplicate_count)

# ==========================================
# 5. HANDLE MISSING VALUES
# ==========================================

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Remove rows without essential review information
df = df.dropna(subset=["Text", "Score"])

# Fill optional text columns
for col in ["Summary"]:
    if col in df.columns:
        df[col] = df[col].fillna("No Summary")

# ==========================================
# 6. TEXT CLEANING
# ==========================================

df["Text"] = (
    df["Text"]
    .astype(str)
    .str.strip()
)

df["Summary"] = (
    df["Summary"]
    .astype(str)
    .str.strip()
)

# Remove empty reviews
df = df[df["Text"].str.len() > 0]

# ==========================================
# 7. DATA TYPE CONVERSION
# ==========================================

df["Score"] = pd.to_numeric(
    df["Score"],
    errors="coerce"
)

df = df.dropna(subset=["Score"])

df["Score"] = df["Score"].astype(int)

# ==========================================
# 8. VALIDATE RATINGS
# ==========================================

df = df[df["Score"].between(1, 5)]

# ==========================================
# 9. FEATURE ENGINEERING
# ==========================================

df["Review_Length"] = df["Text"].str.len()

df["Word_Count"] = (
    df["Text"]
    .str.split()
    .str.len()
)

df["Summary_Length"] = df["Summary"].str.len()

df["Sentiment"] = np.where(
    df["Score"] >= 4,
    "Positive",
    np.where(
        df["Score"] <= 2,
        "Negative",
        "Neutral"
    )
)

# ==========================================
# 10. FINAL DATASET CHECK
# ==========================================

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:", df.shape)

print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

print("\nCleaned Dataset Preview:")
print(df.head())

# ==========================================
# 11. SAVE CLEANED DATASET
# ==========================================

OUTPUT_PATH = os.path.join(
    PROCESSED_DIR,
    "reviews_cleaned.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

# ==========================================
# 12. SAVE CLEANING REPORT
# ==========================================

REPORT_PATH = os.path.join(
    REPORT_DIR,
    "cleaning_report.txt"
)

with open(REPORT_PATH, "w", encoding="utf-8") as file:

    file.write("CUSTOMER REVIEW DATA CLEANING REPORT\n")
    file.write("=" * 60)

    file.write(f"\nOriginal Shape: {pd.read_csv(RAW_PATH).shape}")
    file.write(f"\nFinal Shape: {df.shape}")
    file.write(f"\nDuplicates Removed: {duplicate_count}")

    file.write("\n\nMissing Values:\n")
    file.write(str(df.isnull().sum()))

    file.write("\n\nSentiment Distribution:\n")
    file.write(str(df["Sentiment"].value_counts()))

print("\nCleaned Dataset Saved Successfully!")

print("\nCleaning Report Saved Successfully!")

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED!")
print("=" * 60)