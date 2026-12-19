import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURES_DIR = os.path.join(
    BASE_DIR, "data", "processed", "features"
)

MODELS_DIR = os.path.join(
    BASE_DIR, "models"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

FIGURES_DIR = os.path.join(
    BASE_DIR, "outputs", "figures"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ==========================================
# 2. LOAD BEST MODEL
# ==========================================

print("=" * 60)
print("FINAL MODEL EVALUATION STARTED")
print("=" * 60)

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "best_sentiment_model.pkl"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Best model not found. "
        "Run best_model_selection.py first."
    )

best_model = joblib.load(MODEL_PATH)

print("\nBest Model Loaded Successfully!")
print("Model:", type(best_model).__name__)


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

X_test = load_npz(
    os.path.join(FEATURES_DIR, "tfidf_test.npz")
)

y_test = pd.read_csv(
    os.path.join(FEATURES_DIR, "y_test.csv")
).iloc[:, 0]

print("\nTest Features Shape:", X_test.shape)
print("Test Labels Shape:", y_test.shape)


# ==========================================
# 4. PREDICTION
# ==========================================

print("\nGenerating Predictions...")

start_time = time.perf_counter()

y_pred = best_model.predict(X_test)

prediction_time = (
    time.perf_counter() - start_time
)

print("Prediction Completed!")


# ==========================================
# 5. EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(
    y_test, y_pred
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

print("\n" + "=" * 60)
print("FINAL MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print(
    f"Prediction Time: {prediction_time:.4f} seconds"
)


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

class_report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 60)
print(class_report)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

labels = best_model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nCONFUSION MATRIX")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Final Model Confusion Matrix")
plt.tight_layout()

confusion_path = os.path.join(
    FIGURES_DIR,
    "final_confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 8. SAVE METRICS CSV
# ==========================================

metrics_df = pd.DataFrame([{

    "Model": type(best_model).__name__,

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "Prediction Time": prediction_time

}])

metrics_path = os.path.join(
    REPORT_DIR,
    "final_model_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)


# ==========================================
# 9. SAVE CLASSIFICATION REPORT
# ==========================================

class_report_path = os.path.join(
    REPORT_DIR,
    "final_classification_report.txt"
)

with open(
    class_report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("FINAL MODEL CLASSIFICATION REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write(class_report)


# ==========================================
# 10. SAVE CONFUSION MATRIX CSV
# ==========================================

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_path = os.path.join(
    REPORT_DIR,
    "final_confusion_matrix.csv"
)

cm_df.to_csv(cm_path)


# ==========================================
# 11. SAVE PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({

    "Actual_Sentiment": y_test.to_numpy(),

    "Predicted_Sentiment": y_pred

})

predictions_path = os.path.join(
    REPORT_DIR,
    "final_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ==========================================
# 12. FINAL SUMMARY REPORT
# ==========================================

summary_path = os.path.join(
    REPORT_DIR,
    "final_evaluation_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("FINAL MODEL EVALUATION SUMMARY\n")

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Model: {type(best_model).__name__}\n"
    )

    file.write(
        f"Test Samples: {len(y_test)}\n"
    )

    file.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    file.write(
        f"Precision: {precision:.4f}\n"
    )

    file.write(
        f"Recall: {recall:.4f}\n"
    )

    file.write(
        f"F1 Score: {f1:.4f}\n"
    )

    file.write(
        f"Prediction Time: {prediction_time:.4f} seconds\n"
    )


# ==========================================
# 13. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION COMPLETED!")
print("=" * 60)

print("\nGenerated Reports:")

print("1. final_model_metrics.csv")
print("2. final_classification_report.txt")
print("3. final_confusion_matrix.csv")
print("4. final_predictions.csv")
print("5. final_evaluation_summary.txt")

print("\nGenerated Graph:")

print("6. final_confusion_matrix.png")

print("\nAll files saved successfully!")

