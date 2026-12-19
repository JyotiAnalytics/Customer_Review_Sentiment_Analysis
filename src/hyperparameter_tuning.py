import os
import joblib
import pandas as pd

from scipy.sparse import load_npz

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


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

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TF-IDF TRAINING DATA
# ==========================================

print("=" * 60)
print("HYPERPARAMETER TUNING STARTED")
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
# 3. DEFINE MODELS AND PARAMETERS
# ==========================================

models = {

    "Logistic_Regression": {

        "model": LogisticRegression(
            random_state=42,
            solver="lbfgs",
            max_iter=1000
        ),

        "params": {
            "C": [0.1, 1, 10, 100]
        }
    },


    "Multinomial_Naive_Bayes": {

        "model": MultinomialNB(),

        "params": {
            "alpha": [0.1, 0.5, 1.0, 2.0]
        }
    },


    "Linear_SVM": {

        "model": LinearSVC(
            random_state=42,
            max_iter=2000
        ),

        "params": {
            "C": [0.1, 1, 10, 100]
        }
    }

}


# ==========================================
# 4. HYPERPARAMETER TUNING
# ==========================================

results = []

best_models = {}

for model_name, model_info in models.items():

    print("\n" + "=" * 60)
    print(f"Tuning Model: {model_name}")
    print("=" * 60)

    grid_search = GridSearchCV(

        estimator=model_info["model"],

        param_grid=model_info["params"],

        cv=3,

        scoring="f1_weighted",

        n_jobs=1,

        verbose=2,

        error_score="raise"

    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    best_models[model_name] = best_model

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross Validation Score:")
    print(round(grid_search.best_score_, 4))

    # Save best model

    model_path = os.path.join(
        MODELS_DIR,
        f"{model_name}_best.pkl"
    )

    joblib.dump(best_model, model_path)

    # Store results

    results.append({

        "Model": model_name,

        "Best Parameters": str(
            grid_search.best_params_
        ),

        "Best CV F1 Score": grid_search.best_score_

    })


# ==========================================
# 5. SAVE TUNING RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Best CV F1 Score",
    ascending=False
)

results_path = os.path.join(
    REPORT_DIR,
    "hyperparameter_tuning_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 6. SAVE TEXT REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "hyperparameter_tuning_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("HYPERPARAMETER TUNING REPORT\n")

    file.write("=" * 60 + "\n\n")

    for _, row in results_df.iterrows():

        file.write(f"Model: {row['Model']}\n")

        file.write(
            f"Best Parameters: {row['Best Parameters']}\n"
        )

        file.write(
            f"Best CV F1 Score: {row['Best CV F1 Score']:.4f}\n"
        )

        file.write("-" * 50 + "\n")

    file.write("\nFINAL MODEL RANKING\n")

    file.write(str(results_df.to_string(index=False)))


# ==========================================
# 7. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING COMPLETED!")
print("=" * 60)

print("\nMODEL PERFORMANCE COMPARISON:\n")

print(results_df.to_string(index=False))

print("\nSaved Models:")

for model_name in best_models:

    print(f"{model_name}_best.pkl")

print("\nResults saved successfully!")


