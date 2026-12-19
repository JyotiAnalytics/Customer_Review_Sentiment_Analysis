import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

REPORT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

FIGURES_DIR = os.path.join(
    BASE_DIR, "outputs", "figures"
)

DATA_PATH = os.path.join(
    REPORT_DIR, "final_predictions.csv"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ==========================================
# 2. LOAD PREDICTIONS
# ==========================================

print("=" * 60)
print("ERROR ANALYSIS STARTED")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)

print("\nDataset Preview:")
print(df.head())


# ==========================================
# 3. CHECK PREDICTIONS
# ==========================================

df["Correct_Prediction"] = (
    df["Actual_Sentiment"] ==
    df["Predicted_Sentiment"]
)

correct_count = df["Correct_Prediction"].sum()

incorrect_count = (
    ~df["Correct_Prediction"]
).sum()

total_count = len(df)

accuracy = correct_count / total_count

print("\nTotal Predictions:", total_count)

print("Correct Predictions:", correct_count)

print("Incorrect Predictions:", incorrect_count)

print("Accuracy:", round(accuracy, 4))


# ==========================================
# 4. SEPARATE WRONG PREDICTIONS
# ==========================================

errors_df = df[
    df["Correct_Prediction"] == False
].copy()

print("\nIncorrect Predictions Preview:")
print(errors_df.head(10))


# ==========================================
# 5. ERROR DISTRIBUTION
# ==========================================

error_distribution = pd.crosstab(
    errors_df["Actual_Sentiment"],
    errors_df["Predicted_Sentiment"]
)

print("\nError Distribution:")
print(error_distribution)


# ==========================================
# 6. SAVE ERROR DATA
# ==========================================

error_path = os.path.join(
    REPORT_DIR,
    "incorrect_predictions.csv"
)

errors_df.to_csv(
    error_path,
    index=False
)


# ==========================================
# 7. SENTIMENT ERROR ANALYSIS
# ==========================================

class_error = df.groupby(
    "Actual_Sentiment"
)["Correct_Prediction"].agg(
    ["count", "sum", "mean"]
)

class_error["Error_Count"] = (
    class_error["count"] -
    class_error["sum"]
)

class_error["Accuracy_Percent"] = (
    class_error["mean"] * 100
)

class_error.to_csv(
    os.path.join(
        REPORT_DIR,
        "class_wise_error_analysis.csv"
    )
)

print("\nClass-wise Error Analysis:")
print(class_error)


# ==========================================
# 8. CONFUSION MATRIX HEATMAP
# ==========================================

labels = sorted(
    df["Actual_Sentiment"].dropna().unique()
)

cm = confusion_matrix(
    df["Actual_Sentiment"],
    df["Predicted_Sentiment"],
    labels=labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Error Analysis - Confusion Matrix")

plt.xlabel("Predicted Sentiment")

plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "error_analysis_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 9. ERROR DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

error_counts = (
    errors_df["Actual_Sentiment"]
    .value_counts()
)

error_counts.plot(kind="bar")

plt.title("Incorrect Predictions by Actual Sentiment")

plt.xlabel("Actual Sentiment")

plt.ylabel("Number of Errors")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "error_distribution.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 10. SAVE ERROR ANALYSIS REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "error_analysis_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("ERROR ANALYSIS REPORT\n")

    file.write("=" * 50 + "\n\n")

    file.write(f"Total Predictions: {total_count}\n")

    file.write(f"Correct Predictions: {correct_count}\n")

    file.write(f"Incorrect Predictions: {incorrect_count}\n")

    file.write(f"Accuracy: {accuracy:.4f}\n\n")

    file.write("CLASS-WISE ERROR ANALYSIS\n")

    file.write(class_error.to_string())

    file.write("\n\nERROR DISTRIBUTION\n")

    file.write(error_distribution.to_string())


# ==========================================
# 11. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)

print("ERROR ANALYSIS COMPLETED!")

print("=" * 60)

print("\nGenerated Files:")

print("1. incorrect_predictions.csv")

print("2. class_wise_error_analysis.csv")

print("3. error_analysis_report.txt")

print("4. error_analysis_confusion_matrix.png")

print("5. error_distribution.png")