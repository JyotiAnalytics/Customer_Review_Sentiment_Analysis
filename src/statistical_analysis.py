import os
import pandas as pd
import numpy as np

from scipy import stats
from scipy.stats import (
    ttest_ind,
    chi2_contingency,
    f_oneway,
    skew,
    kurtosis
)

# ==========================================
# 1. BASE DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "reviews_cleaned.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Run data_cleaning.py first!"
    )

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("ADVANCED STATISTICAL ANALYSIS")
print("=" * 70)

# ==========================================
# 3. DESCRIPTIVE STATISTICS
# ==========================================

print("\n1. DESCRIPTIVE STATISTICS")

score = df["Score"]

print("Mean:", score.mean())
print("Median:", score.median())
print("Mode:", score.mode().tolist())

print("Variance:", score.var())
print("Standard Deviation:", score.std())

print("Minimum:", score.min())
print("Maximum:", score.max())

# ==========================================
# 4. SKEWNESS AND KURTOSIS
# ==========================================

print("\n2. SKEWNESS AND KURTOSIS")

print("Skewness:", skew(score))
print("Kurtosis:", kurtosis(score))

# ==========================================
# 5. PERCENTILES
# ==========================================

print("\n3. PERCENTILE ANALYSIS")

for p in [10, 25, 50, 75, 90, 95, 99]:
    print(
        f"{p}th Percentile:",
        np.percentile(score, p)
    )

# ==========================================
# 6. CONFIDENCE INTERVAL
# ==========================================

print("\n4. 95% CONFIDENCE INTERVAL")

confidence = 0.95

sample_mean = score.mean()

standard_error = stats.sem(score)

lower, upper = stats.t.interval(
    confidence,
    df=len(score) - 1,
    loc=sample_mean,
    scale=standard_error
)

print("Lower Bound:", lower)
print("Upper Bound:", upper)

# ==========================================
# 7. PROBABILITY ANALYSIS
# ==========================================

print("\n5. PROBABILITY ANALYSIS")

total = len(df)

positive_count = (df["Sentiment"] == "Positive").sum()

negative_count = (df["Sentiment"] == "Negative").sum()

neutral_count = (df["Sentiment"] == "Neutral").sum()

print("P(Positive):", positive_count / total)

print("P(Negative):", negative_count / total)

print("P(Neutral):", neutral_count / total)

# ==========================================
# 8. ONE SAMPLE T-TEST
# ==========================================

print("\n6. ONE SAMPLE T-TEST")

t_stat, p_value = stats.ttest_1samp(
    score,
    popmean=3
)

print("T Statistics:", t_stat)

print("P Value:", p_value)

if p_value < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

# ==========================================
# 9. CHI-SQUARE TEST
# ==========================================

print("\n7. CHI-SQUARE TEST")

contingency_table = pd.crosstab(
    df["Score"],
    df["Sentiment"]
)

chi_stat, chi_p, dof, expected = chi2_contingency(
    contingency_table
)

print("Chi-Square Statistic:", chi_stat)

print("P Value:", chi_p)

print("Degrees of Freedom:", dof)

# ==========================================
# 10. ANOVA TEST
# ==========================================

print("\n8. ANOVA TEST")

positive = df.loc[
    df["Sentiment"] == "Positive",
    "Review_Length"
]

negative = df.loc[
    df["Sentiment"] == "Negative",
    "Review_Length"
]

neutral = df.loc[
    df["Sentiment"] == "Neutral",
    "Review_Length"
]

f_stat, anova_p = f_oneway(
    positive,
    negative,
    neutral
)

print("F Statistics:", f_stat)

print("P Value:", anova_p)

# ==========================================
# 11. TWO SAMPLE T-TEST
# ==========================================

print("\n9. TWO SAMPLE T-TEST")

t_stat, p_value = ttest_ind(
    positive,
    negative,
    equal_var=False
)

print("T Statistics:", t_stat)

print("P Value:", p_value)

# ==========================================
# 12. NORMALITY TEST
# ==========================================

print("\n10. NORMALITY TEST")

sample = score.sample(
    min(5000, len(score)),
    random_state=42
)

shapiro_stat, shapiro_p = stats.shapiro(sample)

print("Shapiro Statistic:", shapiro_stat)

print("Shapiro P Value:", shapiro_p)

# ==========================================
# 13. SAVE REPORT
# ==========================================

REPORT_PATH = os.path.join(
    REPORT_DIR,
    "statistical_analysis_report.txt"
)

with open(REPORT_PATH, "w", encoding="utf-8") as file:

    file.write("ADVANCED STATISTICAL ANALYSIS REPORT\n")

    file.write("=" * 60)

    file.write(f"\nMean: {score.mean()}")

    file.write(f"\nMedian: {score.median()}")

    file.write(f"\nMode: {score.mode().tolist()}")

    file.write(f"\nVariance: {score.var()}")

    file.write(f"\nStandard Deviation: {score.std()}")

    file.write(f"\nSkewness: {skew(score)}")

    file.write(f"\nKurtosis: {kurtosis(score)}")

    file.write(f"\n95% CI: ({lower}, {upper})")

    file.write(f"\nT-Test P Value: {p_value}")

    file.write(f"\nANOVA P Value: {anova_p}")

print("\nStatistical Report Saved Successfully!")

print("\n" + "=" * 70)

print("STATISTICAL ANALYSIS COMPLETED!")

print("=" * 70)