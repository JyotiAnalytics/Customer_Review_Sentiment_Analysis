import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
    "processed",
    "reviews_cleaned.csv"
)

FIGURE_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "figures"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================
# 3. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Run data_cleaning.py first!"
    )

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("CUSTOMER REVIEW SENTIMENT ANALYSIS - EDA")
print("=" * 70)

print("\nDataset Shape:", df.shape)

# ==========================================
# 4. BASIC STATISTICS
# ==========================================

print("\n1. BASIC STATISTICS")

print(df.describe())

# ==========================================
# 5. SENTIMENT DISTRIBUTION
# ==========================================

print("\n2. SENTIMENT DISTRIBUTION")

print(df["Sentiment"].value_counts())

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Sentiment",
    order=["Positive", "Neutral", "Negative"]
)

plt.title("Customer Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "sentiment_distribution.png")
)

plt.close()

# ==========================================
# 6. RATING DISTRIBUTION
# ==========================================

print("\n3. RATING DISTRIBUTION")

print(df["Score"].value_counts().sort_index())

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Score"
)

plt.title("Customer Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "rating_distribution.png")
)

plt.close()

# ==========================================
# 7. REVIEW LENGTH ANALYSIS
# ==========================================

print("\n4. REVIEW LENGTH ANALYSIS")

print(df["Review_Length"].describe())

plt.figure(figsize=(10, 5))

sns.histplot(
    df["Review_Length"],
    bins=50,
    kde=True
)

plt.title("Review Length Distribution")

plt.xlabel("Review Length")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "review_length_distribution.png")
)

plt.close()

# ==========================================
# 8. WORD COUNT ANALYSIS
# ==========================================

print("\n5. WORD COUNT ANALYSIS")

print(df["Word_Count"].describe())

plt.figure(figsize=(10, 5))

sns.histplot(
    df["Word_Count"],
    bins=50,
    kde=True
)

plt.title("Review Word Count Distribution")

plt.xlabel("Word Count")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "word_count_distribution.png")
)

plt.close()

# ==========================================
# 9. SENTIMENT VS RATING
# ==========================================

print("\n6. SENTIMENT VS RATING")

sentiment_rating = pd.crosstab(
    df["Score"],
    df["Sentiment"]
)

print(sentiment_rating)

plt.figure(figsize=(9, 5))

sns.heatmap(
    sentiment_rating,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Sentiment vs Rating")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "sentiment_rating_heatmap.png")
)

plt.close()

# ==========================================
# 10. REVIEW LENGTH BY SENTIMENT
# ==========================================

print("\n7. REVIEW LENGTH BY SENTIMENT")

print(
    df.groupby("Sentiment")["Review_Length"].mean()
)

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Sentiment",
    y="Review_Length"
)

plt.title("Review Length by Sentiment")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "review_length_sentiment.png")
)

plt.close()

# ==========================================
# 11. CORRELATION ANALYSIS
# ==========================================

print("\n8. CORRELATION ANALYSIS")

numeric_df = df.select_dtypes(
    include=np.number
)

correlation = numeric_df.corr()

print(correlation)

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Feature Correlation")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "correlation_heatmap.png")
)

plt.close()

# ==========================================
# 12. OUTLIER ANALYSIS
# ==========================================

print("\n9. OUTLIER ANALYSIS")

Q1 = df["Review_Length"].quantile(0.25)

Q3 = df["Review_Length"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Review_Length"] < lower_limit) |
    (df["Review_Length"] > upper_limit)
]

print("Lower Limit:", lower_limit)

print("Upper Limit:", upper_limit)

print("Total Outliers:", len(outliers))

# ==========================================
# 13. TOP REVIEWED PRODUCTS
# ==========================================

print("\n10. TOP REVIEWED PRODUCTS")

if "ProductId" in df.columns:

    top_products = (
        df["ProductId"]
        .value_counts()
        .head(10)
    )

    print(top_products)

    plt.figure(figsize=(12, 6))

    top_products.plot(kind="bar")

    plt.title("Top 10 Most Reviewed Products")

    plt.xlabel("Product ID")

    plt.ylabel("Review Count")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, "top_reviewed_products.png")
    )

    plt.close()

# ==========================================
# 14. SAVE EDA REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "eda_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("CUSTOMER REVIEW EDA REPORT\n")

    file.write("=" * 60)

    file.write(f"\nDataset Shape: {df.shape}")

    file.write("\n\nSentiment Distribution:\n")

    file.write(str(df["Sentiment"].value_counts()))

    file.write("\n\nRating Distribution:\n")

    file.write(str(df["Score"].value_counts()))

    file.write("\n\nReview Length Statistics:\n")

    file.write(str(df["Review_Length"].describe()))

    file.write("\n\nCorrelation:\n")

    file.write(str(correlation))

    file.write(f"\n\nTotal Outliers: {len(outliers)}")

print("\nEDA Report Saved Successfully!")

print("\nAll Visualizations Saved Successfully!")

print("\n" + "=" * 70)

print("EXPLORATORY DATA ANALYSIS COMPLETED!")

print("=" * 70)