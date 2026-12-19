import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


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

MODEL_DIR = os.path.join(BASE_DIR, "models")

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

FIGURE_DIR = os.path.join(
    BASE_DIR, "outputs", "figures"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading processed review dataset...")

df = pd.read_csv(DATA_PATH)

TEXT_COLUMN = "Lemmatized_Text"

df = df.dropna(subset=[TEXT_COLUMN]).copy()

df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)

df = df[
    df[TEXT_COLUMN].str.strip().ne("")
].copy()

print("Dataset Shape:", df.shape)


# ==========================================
# 3. SAMPLE DATA
# ==========================================

SAMPLE_SIZE = min(30000, len(df))

sample_df = df.sample(
    n=SAMPLE_SIZE,
    random_state=42
).copy()

print("\nSample Size:", len(sample_df))


# ==========================================
# 4. COUNT VECTORIZATION
# ==========================================

print("\nApplying CountVectorizer...")

vectorizer = CountVectorizer(
    max_features=5000,
    min_df=10,
    max_df=0.95,
    dtype=np.int32
)

document_term_matrix = vectorizer.fit_transform(
    sample_df[TEXT_COLUMN]
)

print("Document-Term Matrix Shape:",
      document_term_matrix.shape)


# ==========================================
# 5. LDA MODEL
# ==========================================

print("\nTraining LDA Topic Model...")

lda_model = LatentDirichletAllocation(
    n_components=8,
    random_state=42,
    learning_method="batch",
    max_iter=10,
    n_jobs=1,
    verbose=1
)

lda_model.fit(document_term_matrix)

print("\nLDA Training Completed!")


# ==========================================
# 6. EXTRACT TOPIC KEYWORDS
# ==========================================

feature_names = vectorizer.get_feature_names_out()

topic_data = []

for topic_number, topic in enumerate(
    lda_model.components_
):

    top_indices = topic.argsort()[-10:][::-1]

    top_words = [
        feature_names[index]
        for index in top_indices
    ]

    topic_data.append({
        "Topic": topic_number + 1,
        "Top_Keywords": ", ".join(top_words)
    })

topic_df = pd.DataFrame(topic_data)

topic_path = os.path.join(
    OUTPUT_DIR,
    "topic_keywords.csv"
)

topic_df.to_csv(topic_path, index=False)

print("\nTOPIC KEYWORDS:")
print(topic_df.to_string(index=False))


# ==========================================
# 7. DOCUMENT TOPIC ASSIGNMENT
# ==========================================

print("\nAssigning Topics to Reviews...")

topic_probabilities = lda_model.transform(
    document_term_matrix
)

sample_df["Dominant_Topic"] = (
    topic_probabilities.argmax(axis=1) + 1
)

sample_df["Topic_Probability"] = (
    topic_probabilities.max(axis=1)
)

results_path = os.path.join(
    OUTPUT_DIR,
    "topic_modeling_results.csv"
)

sample_df.to_csv(results_path, index=False)


# ==========================================
# 8. TOPIC DISTRIBUTION
# ==========================================

topic_counts = (
    sample_df["Dominant_Topic"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(10, 6))

topic_counts.plot(kind="bar")

plt.title("Customer Review Topic Distribution")
plt.xlabel("Topic Number")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "topic_distribution.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 9. SAVE MODELS
# ==========================================

joblib.dump(
    lda_model,
    os.path.join(MODEL_DIR, "lda_topic_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "topic_vectorizer.pkl")
)


# ==========================================
# 10. SAVE REPORT
# ==========================================

report_path = os.path.join(
    OUTPUT_DIR,
    "topic_modeling_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("CUSTOMER REVIEW TOPIC MODELING REPORT\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Original Dataset Rows: {len(df)}\n")
    file.write(f"Sample Size: {len(sample_df)}\n")
    file.write("Algorithm: Latent Dirichlet Allocation\n")
    file.write("Number of Topics: 8\n\n")

    file.write("TOPIC KEYWORDS\n")
    file.write("-" * 50 + "\n")

    for _, row in topic_df.iterrows():

        file.write(
            f"\nTopic {row['Topic']}: "
            f"{row['Top_Keywords']}\n"
        )

print("\nTOPIC MODELING COMPLETED!")

print("\nSaved Files:")
print("1. topic_keywords.csv")
print("2. topic_modeling_results.csv")
print("3. topic_modeling_report.txt")
print("4. topic_distribution.png")
print("5. lda_topic_model.pkl")
print("6. topic_vectorizer.pkl")