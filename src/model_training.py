import os
import time
import joblib
import pandas as pd

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier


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

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD FEATURE DATA
# ==========================================

print("=" * 60)
print("MACHINE LEARNING MODEL TRAINING")
print("=" * 60)

X_train = load_npz(
    os.path.join(FEATURES_DIR, "tfidf_train.npz")
)

X_test = load_npz(
    os.path.join(FEATURES_DIR, "tfidf_test.npz")
)

y_train = pd.read_csv(
    os.path.join(FEATURES_DIR, "y_train.csv")
).squeeze("columns")

y_test = pd.read_csv(
    os.path.join(FEATURES_DIR, "y_test.csv")
).squeeze("columns")


print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)


# ==========================================
# 3. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic_Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Multinomial_Naive_Bayes": MultinomialNB(
        alpha=1.0
    ),

    "Linear_SVM": LinearSVC(
        max_iter=2000,
        random_state=42
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=50,
        max_depth=30,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42
    )

}


# ==========================================
# 4. TRAIN MODELS
# ==========================================

training_results = []

print("\n" + "=" * 60)
print("MODEL TRAINING STARTED")
print("=" * 60)


for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    start_time = time.time()

    try:

        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        model_path = os.path.join(
            MODELS_DIR,
            f"{model_name}.pkl"
        )

        joblib.dump(model, model_path)

        training_results.append({

            "Model": model_name,

            "Training_Time_Seconds": round(
                training_time, 2
            ),

            "Status": "Success"

        })

        print("Training Completed!")
        print("Training Time:", round(training_time, 2), "seconds")
        print("Model Saved:", model_path)

    except Exception as error:

        training_results.append({

            "Model": model_name,

            "Training_Time_Seconds": None,

            "Status": f"Failed: {error}"

        })

        print("Training Failed:", error)


# ==========================================
# 5. SAVE TRAINING RESULTS
# ==========================================

results_df = pd.DataFrame(training_results)

results_path = os.path.join(
    REPORT_DIR,
    "model_training_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 6. SAVE TRAINING REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "model_training_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("MACHINE LEARNING MODEL TRAINING REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Training Dataset Shape: {X_train.shape}\n"
    )

    file.write(
        f"Testing Dataset Shape: {X_test.shape}\n\n"
    )

    file.write("MODEL TRAINING RESULTS\n")

    file.write("-" * 60 + "\n")

    file.write(
        results_df.to_string(index=False)
    )

    file.write("\n\nTraining Process Completed.\n")


# ==========================================
# 7. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED!")
print("=" * 60)

print("\nTraining Results:")

print(results_df)

print("\nGenerated Files:")

print("1. models/Logistic_Regression.pkl")
print("2. models/Multinomial_Naive_Bayes.pkl")
print("3. models/Linear_SVM.pkl")
print("4. models/Random_Forest.pkl")

print("5. outputs/reports/model_training_results.csv")
print("6. outputs/reports/model_training_report.txt")

print("\nAll training results saved!")
