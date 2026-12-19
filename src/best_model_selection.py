import os
import joblib
import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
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

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD CROSS VALIDATION RESULTS
# ==========================================

RESULTS_PATH = os.path.join(
    REPORT_DIR,
    "cross_validation_results.csv"
)

if not os.path.exists(RESULTS_PATH):
    raise FileNotFoundError(
        "Cross validation results not found. "
        "Run cross_validation.py first."
    )

results_df = pd.read_csv(RESULTS_PATH)

print("=" * 60)
print("BEST MODEL SELECTION STARTED")
print("=" * 60)

print("\nCross Validation Results:")
print(results_df.to_string(index=False))


# ==========================================
# 3. SELECT BEST MODEL
# ==========================================

results_df = results_df.sort_values(
    by="Mean F1 Score",
    ascending=False
)

best_model_name = results_df.iloc[0]["Model"]

best_f1_score = results_df.iloc[0]["Mean F1 Score"]


# ==========================================
# 4. MODEL FILE MAPPING
# ==========================================

model_files = {

    "Logistic Regression":
        "Logistic_Regression_best.pkl",

    "Multinomial Naive Bayes":
        "Multinomial_Naive_Bayes_best.pkl",

    "Linear SVM":
        "Linear_SVM_best.pkl"

}

if best_model_name not in model_files:
    raise ValueError(
        f"Unknown model name: {best_model_name}"
    )


# ==========================================
# 5. LOAD BEST MODEL
# ==========================================

best_model_path = os.path.join(
    MODELS_DIR,
    model_files[best_model_name]
)

if not os.path.exists(best_model_path):
    raise FileNotFoundError(
        f"Best model file not found: {best_model_path}"
    )

best_model = joblib.load(best_model_path)


# ==========================================
# 6. SAVE FINAL BEST MODEL
# ==========================================

final_model_path = os.path.join(
    MODELS_DIR,
    "best_sentiment_model.pkl"
)

joblib.dump(
    best_model,
    final_model_path
)


# ==========================================
# 7. SAVE MODEL INFORMATION
# ==========================================

model_info = {

    "Best Model": best_model_name,

    "Cross Validation F1 Score": best_f1_score,

    "Model File": "best_sentiment_model.pkl"

}

info_df = pd.DataFrame([model_info])

info_path = os.path.join(
    REPORT_DIR,
    "best_model_information.csv"
)

info_df.to_csv(
    info_path,
    index=False
)


# ==========================================
# 8. SAVE TEXT REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "best_model_selection_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("BEST MODEL SELECTION REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Selected Model: {best_model_name}\n"
    )

    file.write(
        f"Cross Validation F1 Score: {best_f1_score:.4f}\n"
    )

    file.write(
        "\nSaved Model: best_sentiment_model.pkl\n"
    )


# ==========================================
# 9. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("BEST MODEL SELECTION COMPLETED!")
print("=" * 60)

print("\nSelected Model:", best_model_name)

print("Cross Validation F1 Score:",
      round(best_f1_score, 4))

print("\nFinal Model Saved:")
print(final_model_path)

print("\nModel Information Saved Successfully!")