
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from scipy.sparse import save_npz


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "reviews_text_processed.csv"
)

FEATURES_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "features"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

# Automatic folder creation

os.makedirs(FEATURES_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("=" * 60)
print("FEATURE EXTRACTION STARTED")
print("=" * 60)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)

TEXT_COLUMN = "Lemmatized_Text"
TARGET_COLUMN = "Sentiment"

if TEXT_COLUMN not in df.columns:
    raise ValueError(
        f"{TEXT_COLUMN} column not found!"
    )

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"{TARGET_COLUMN} column not found!"
    )


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

df = df.dropna(
    subset=[TARGET_COLUMN]
).copy()

df[TEXT_COLUMN] = (
    df[TEXT_COLUMN]
    .fillna("")
    .astype(str)
)

df = df[
    df[TEXT_COLUMN].str.strip() != ""
].copy()

X = df[TEXT_COLUMN]
y = df[TARGET_COLUMN]

print("\nClean Dataset Shape:", df.shape)


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================================
# 5. BAG OF WORDS
# ==========================================

print("\n" + "=" * 60)
print("BAG OF WORDS FEATURE EXTRACTION")
print("=" * 60)

bow_vectorizer = CountVectorizer(
    max_features=10000,
    min_df=5,
    max_df=0.95,
    ngram_range=(1, 2),
    dtype=np.int32
)

X_train_bow = bow_vectorizer.fit_transform(
    X_train
)

X_test_bow = bow_vectorizer.transform(
    X_test
)

print("\nBoW Training Shape:", X_train_bow.shape)
print("BoW Testing Shape:", X_test_bow.shape)


# Save BoW matrices

save_npz(
    os.path.join(
        FEATURES_DIR,
        "bow_train.npz"
    ),
    X_train_bow
)

save_npz(
    os.path.join(
        FEATURES_DIR,
        "bow_test.npz"
    ),
    X_test_bow
)


# Save BoW Vectorizer

joblib.dump(
    bow_vectorizer,
    os.path.join(
        MODEL_DIR,
        "bow_vectorizer.pkl"
    )
)

bow_features = bow_vectorizer.get_feature_names_out()

pd.DataFrame({
    "Feature": bow_features
}).to_csv(
    os.path.join(
        FEATURES_DIR,
        "bow_vocabulary.csv"
    ),
    index=False
)

print("\nBoW Vectorizer Saved Successfully!")


# ==========================================
# 6. TF-IDF
# ==========================================

print("\n" + "=" * 60)
print("TF-IDF FEATURE EXTRACTION")
print("=" * 60)

tfidf_vectorizer = TfidfVectorizer(
    max_features=10000,
    min_df=5,
    max_df=0.95,
    ngram_range=(1, 2),
    sublinear_tf=True,
    dtype=np.float32
)

X_train_tfidf = tfidf_vectorizer.fit_transform(
    X_train
)

X_test_tfidf = tfidf_vectorizer.transform(
    X_test
)

print("\nTF-IDF Training Shape:", X_train_tfidf.shape)
print("TF-IDF Testing Shape:", X_test_tfidf.shape)


# Save TF-IDF matrices

save_npz(
    os.path.join(
        FEATURES_DIR,
        "tfidf_train.npz"
    ),
    X_train_tfidf
)

save_npz(
    os.path.join(
        FEATURES_DIR,
        "tfidf_test.npz"
    ),
    X_test_tfidf
)


# Save TF-IDF Vectorizer

joblib.dump(
    tfidf_vectorizer,
    os.path.join(
        MODEL_DIR,
        "tfidf_vectorizer.pkl"
    )
)

tfidf_features = tfidf_vectorizer.get_feature_names_out()

pd.DataFrame({
    "Feature": tfidf_features
}).to_csv(
    os.path.join(
        FEATURES_DIR,
        "tfidf_vocabulary.csv"
    ),
    index=False
)

print("\nTF-IDF Vectorizer Saved Successfully!")


# ==========================================
# 7. SAVE TARGET LABELS
# ==========================================

y_train.to_csv(
    os.path.join(
        FEATURES_DIR,
        "y_train.csv"
    ),
    index=False
)

y_test.to_csv(
    os.path.join(
        FEATURES_DIR,
        "y_test.csv"
    ),
    index=False
)

print("\nTarget Labels Saved Successfully!")


# ==========================================
# 8. SPARSITY CALCULATION
# ==========================================

total_elements = (
    X_train_tfidf.shape[0] *
    X_train_tfidf.shape[1]
)

sparsity = (
    1 - X_train_tfidf.nnz / total_elements
) * 100

print(
    "\nTF-IDF Sparsity:",
    round(sparsity, 2),
    "%"
)


# ==========================================
# 9. FEATURE EXTRACTION REPORT
# ==========================================

report_path = os.path.join(
    REPORT_DIR,
    "feature_extraction_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("FEATURE EXTRACTION REPORT\n")

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Original Dataset Shape: {df.shape}\n"
    )

    file.write(
        f"Training Samples: {len(X_train)}\n"
    )

    file.write(
        f"Testing Samples: {len(X_test)}\n\n"
    )

    file.write("BAG OF WORDS\n")

    file.write("-" * 40 + "\n")

    file.write(
        f"Training Shape: {X_train_bow.shape}\n"
    )

    file.write(
        f"Testing Shape: {X_test_bow.shape}\n"
    )

    file.write(
        f"Vocabulary Size: {len(bow_features)}\n\n"
    )

    file.write("TF-IDF\n")

    file.write("-" * 40 + "\n")

    file.write(
        f"Training Shape: {X_train_tfidf.shape}\n"
    )

    file.write(
        f"Testing Shape: {X_test_tfidf.shape}\n"
    )

    file.write(
        f"Vocabulary Size: {len(tfidf_features)}\n"
    )

    file.write(
        f"Sparsity: {sparsity:.2f}%\n"
    )


# ==========================================
# 10. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 60)

print("FEATURE EXTRACTION COMPLETED!")

print("=" * 60)

print("\nGenerated Files:")

print("\nFEATURES:")

print("1. bow_train.npz")
print("2. bow_test.npz")
print("3. bow_vocabulary.csv")
print("4. tfidf_train.npz")
print("5. tfidf_test.npz")
print("6. tfidf_vocabulary.csv")
print("7. y_train.csv")
print("8. y_test.csv")

print("\nMODELS:")

print("9. bow_vectorizer.pkl")
print("10. tfidf_vectorizer.pkl")

print("\nREPORTS:")

print("11. feature_extraction_report.txt")

print("\nAll files saved successfully!")
