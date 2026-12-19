import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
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

MODELS_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

FIGURES_DIR = os.path.join(
    BASE_DIR, "outputs", "figures"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("=" * 60)
print("MODEL EVALUATION STARTED")
print("=" * 60)

X_test = load_npz(
    os.path.join(FEATURES_DIR, "tfidf_test.npz")
)

y_test = pd.read_csv(
    os.path.join(FEATURES_DIR, "y_test.csv")
).squeeze("columns")

print("\nTest Features Shape:", X_test.shape)
print("Test Labels Shape:", y_test.shape)


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

model_names = [
    "Logistic_Regression",
    "Multinomial_Naive_Bayes",
    "Linear_SVM",
    "Random_Forest"
]

results = []
reports = {}

labels = sorted(y_test.unique())


# ==========================================
# 4. MODEL EVALUATION
# ==========================================

for model_name in model_names:

    model_path = os.path.join(
        MODELS_DIR,
        f"{model_name}.pkl"
    )

    if not os.path.exists(model_path):

        print(f"\nSkipping {model_name}: Model file not found.")
        continue

    print("\nEvaluating:", model_name)

    model = joblib.load(model_path)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    reports[model_name] = report

    # Multiclass ROC-AUC where probabilities/scores are available
    roc_auc = np.nan

    try:

        if hasattr(model, "predict_proba"):

            y_score = model.predict_proba(X_test)

        elif hasattr(model, "decision_function"):

            y_score = model.decision_function(X_test)

        else:

            y_score = None

        if y_score is not None:

            roc_auc = roc_auc_score(
                y_test,
                y_score,
                multi_class="ovr",
                average="weighted",
                labels=model.classes_
            )

    except (ValueError, TypeError) as error:

        print("ROC-AUC unavailable:", error)

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1_Score": f1,

        "ROC_AUC": roc_auc

    })

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{model_name} Confusion Matrix")

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURES_DIR,
            f"{model_name}_confusion_matrix.png"
        )
    )

    plt.close()

    # ======================================
    # CLASSIFICATION REPORT
    # ======================================

    report_path = os.path.join(
        REPORT_DIR,
        f"{model_name}_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(f"{model_name} CLASSIFICATION REPORT\n")

        file.write("=" * 60 + "\n\n")

        file.write(report)


# ==========================================
# 5. SAVE MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:

    raise RuntimeError(
        "No trained model was available for evaluation."
    )

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

results_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 6. METRICS COMPARISON GRAPH
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score"
]

plot_df = results_df.set_index("Model")[metrics]

plot_df.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Machine Learning Model Performance Comparison")

plt.ylabel("Score")

plt.xlabel("Models")

plt.ylim(0, 1)

plt.xticks(rotation=20)

plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "model_performance_comparison.png"
    )
)

plt.close()


# ==========================================
# 7. SAVE FINAL EVALUATION REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "model_evaluation_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("MODEL EVALUATION REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write(results_df.to_string(index=False))

    file.write("\n\n")

    for model_name, report in reports.items():

        file.write("\n" + "=" * 60 + "\n")

        file.write(model_name + "\n")

        file.write("=" * 60 + "\n\n")

        file.write(report)


# ==========================================
# 8. BEST MODEL
# ==========================================

best_model = results_df.iloc[0]

print("\n" + "=" * 60)

print("MODEL EVALUATION COMPLETED!")

print("=" * 60)

print("\nMODEL COMPARISON:")

print(results_df.to_string(index=False))

print("\nBEST MODEL:", best_model["Model"])

print("BEST F1 SCORE:", round(best_model["F1_Score"], 4))

print("\nGenerated Files:")

print("1. model_comparison.csv")

print("2. model_evaluation_report.txt")

print("3. Individual classification reports")

print("4. Confusion matrix images")

print("5. model_performance_comparison.png")

print("\nAll evaluation results saved successfully!")

