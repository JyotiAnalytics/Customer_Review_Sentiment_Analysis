import os
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.model_selection import StratifiedKFold, cross_validate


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
# 2. LOAD TRAINING DATA
# ==========================================

print("=" * 60)
print("CROSS VALIDATION STARTED")
print("=" * 60)

X_train = load_npz(
    os.path.join(FEATURES_DIR, "tfidf_train.npz")
)

y_train = pd.read_csv(
    os.path.join(FEATURES_DIR, "y_train.csv")
).iloc[:, 0]

print("\nTraining Features Shape:", X_train.shape)
print("Training Labels Shape:", y_train.shape)


# ==========================================
# 3. LOAD TUNED MODELS
# ==========================================

model_files = {

    "Logistic Regression":
        "Logistic_Regression_best.pkl",

    "Multinomial Naive Bayes":
        "Multinomial_Naive_Bayes_best.pkl",

    "Linear SVM":
        "Linear_SVM_best.pkl"

}

models = {}

for model_name, filename in model_files.items():

    model_path = os.path.join(
        MODELS_DIR,
        filename
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run hyperparameter_tuning.py first."
        )

    models[model_name] = joblib.load(model_path)


# ==========================================
# 4. STRATIFIED K-FOLD
# ==========================================

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 5. SCORING METRICS
# ==========================================

scoring = {

    "accuracy": "accuracy",

    "precision": "precision_weighted",

    "recall": "recall_weighted",

    "f1": "f1_weighted"

}


# ==========================================
# 6. CROSS VALIDATION
# ==========================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Cross Validating: {model_name}")
    print("=" * 60)

    cv_results = cross_validate(

        estimator=model,

        X=X_train,

        y=y_train,

        cv=cv_strategy,

        scoring=scoring,

        n_jobs=1,

        return_train_score=False

    )

    accuracy_scores = cv_results["test_accuracy"]

    precision_scores = cv_results["test_precision"]

    recall_scores = cv_results["test_recall"]

    f1_scores = cv_results["test_f1"]

    print("\nAccuracy Scores:", accuracy_scores)

    print("Mean Accuracy:",
          round(np.mean(accuracy_scores), 4))

    print("Mean Precision:",
          round(np.mean(precision_scores), 4))

    print("Mean Recall:",
          round(np.mean(recall_scores), 4))

    print("Mean F1 Score:",
          round(np.mean(f1_scores), 4))

    print("F1 Standard Deviation:",
          round(np.std(f1_scores), 4))

    results.append({

        "Model": model_name,

        "Mean Accuracy": np.mean(accuracy_scores),

        "Mean Precision": np.mean(precision_scores),

        "Mean Recall": np.mean(recall_scores),

        "Mean F1 Score": np.mean(f1_scores),

        "F1 Standard Deviation": np.std(f1_scores)

    })


# ==========================================
# 7. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean F1 Score",
    ascending=False
)

print("\n" + "=" * 60)
print("CROSS VALIDATION MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))


# ==========================================
# 8. SAVE CSV REPORT
# ==========================================

csv_path = os.path.join(
    REPORT_DIR,
    "cross_validation_results.csv"
)

results_df.to_csv(
    csv_path,
    index=False
)


# ==========================================
# 9. SAVE TEXT REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "cross_validation_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("CROSS VALIDATION REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write("Cross Validation: Stratified K-Fold\n")
    file.write("Number of Folds: 5\n\n")

    file.write(results_df.to_string(index=False))

    file.write("\n\nCONCLUSION\n")

    best_model = results_df.iloc[0]

    file.write(
        f"Best Model: {best_model['Model']}\n"
    )

    file.write(
        f"Best Mean F1 Score: "
        f"{best_model['Mean F1 Score']:.4f}\n"
    )


# ==========================================
# 10. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("CROSS VALIDATION COMPLETED!")
print("=" * 60)

print("\nBest Model:",
      results_df.iloc[0]["Model"])

print("\nReports Saved Successfully!")

print("\n1. cross_validation_results.csv")
print("2. cross_validation_report.txt")