import os
import time
import joblib
import pandas as pd
import numpy as np

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURES_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "features"
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("=" * 60)
print("MODEL COMPARISON STARTED")
print("=" * 60)

X_test = load_npz(
    os.path.join(FEATURES_DIR, "tfidf_test.npz")
)

y_test = pd.read_csv(
    os.path.join(FEATURES_DIR, "y_test.csv")
).iloc[:, 0]

print("\nTest Features Shape:", X_test.shape)
print("Test Labels Shape:", y_test.shape)


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

model_files = {

    "Logistic Regression":
        "Logistic_Regression_best.pkl",

    "Multinomial Naive Bayes":
        "Multinomial_Naive_Bayes_best.pkl",

    "Linear SVM":
        "Linear_SVM_best.pkl"

}


# ==========================================
# 4. MODEL COMPARISON
# ==========================================

results = []

report_text = []

for model_name, filename in model_files.items():

    print("\n" + "=" * 60)
    print(f"Evaluating: {model_name}")
    print("=" * 60)

    model_path = os.path.join(
        MODELS_DIR,
        filename
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = joblib.load(model_path)

    # Prediction Time

    start_time = time.perf_counter()

    y_pred = model.predict(X_test)

    prediction_time = (
        time.perf_counter() - start_time
    )

    # Evaluation Metrics

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # Classification Report

    class_report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # Confusion Matrix

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Prediction Time:", round(prediction_time, 4), "seconds")

    print("\nClassification Report:")
    print(class_report)

    print("\nConfusion Matrix:")
    print(cm)

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "Prediction Time (Seconds)": prediction_time

    })

    report_text.append(
        f"\nMODEL: {model_name}\n"
        + "=" * 50
        + "\n"
        + class_report
        + "\nConfusion Matrix:\n"
        + str(cm)
        + "\n"
    )


# ==========================================
# 5. CREATE COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))


# ==========================================
# 6. BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

print("\nBest Model Based on Test F1 Score:")
print(best_model_name)


# ==========================================
# 7. SAVE CSV RESULTS
# ==========================================

csv_path = os.path.join(
    REPORT_DIR,
    "model_comparison_results.csv"
)

results_df.to_csv(
    csv_path,
    index=False
)


# ==========================================
# 8. SAVE TEXT REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "model_comparison_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("MODEL COMPARISON REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write(
        results_df.to_string(index=False)
    )

    file.write("\n\nBEST MODEL:\n")

    file.write(best_model_name)

    file.write("\n\nCLASSIFICATION REPORTS\n")

    for report in report_text:
        file.write(report)


# ==========================================
# 9. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("MODEL COMPARISON COMPLETED!")
print("=" * 60)

print("\nGenerated Files:")
print("1. model_comparison_results.csv")
print("2. model_comparison_report.txt")

print("\nBest Model:", best_model_name)