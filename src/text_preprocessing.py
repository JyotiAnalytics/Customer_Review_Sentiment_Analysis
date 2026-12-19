import os
import re
from functools import lru_cache

import pandas as pd
import numpy as np
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# ==========================================
# 1. DOWNLOAD NLTK RESOURCES
# ==========================================

resources = [
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4")
]

for path, package in resources:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(package)

# ==========================================
# 2. PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "reviews_cleaned.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================
# 3. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Run data_cleaning.py first!")

df = pd.read_csv(DATA_PATH)

# Testing pain: uncomment kari chhota sample re pahile run karantu
# df = df.head(5000)

print("=" * 70)
print("FAST NLP TEXT PREPROCESSING")
print("=" * 70)
print("\nOriginal Dataset Shape:", df.shape)

# ==========================================
# 4. INITIALIZE NLP TOOLS
# ==========================================

stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"no", "nor", "not", "never"}

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# ==========================================
# 5. FAST TEXT CLEANING (regex compiled once)
# ==========================================

contractions = {
    "can't": "cannot", "won't": "will not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "it's": "it is", "i'm": "i am", "you're": "you are",
    "they're": "they are", "we're": "we are", "i've": "i have",
    "we've": "we have", "they've": "they have"
}

CONTRACTION_RE = re.compile("|".join(re.escape(k) for k in contractions))
HTML_RE = re.compile(r"<.*?>")
URL_RE = re.compile(r"http\S+|www\S+")
EMAIL_RE = re.compile(r"\S+@\S+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")


def clean_text(text):
    text = str(text).lower().replace("’", "'")
    text = CONTRACTION_RE.sub(lambda m: contractions[m.group(0)], text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


# ==========================================
# 6. CACHED STEMMING & LEMMATIZATION
# ==========================================

@lru_cache(maxsize=None)
def stem_word(word):
    return stemmer.stem(word)


@lru_cache(maxsize=None)
def lemma_word(word):
    return lemmatizer.lemmatize(word)


# ==========================================
# 7. APPLY PREPROCESSING
# ==========================================

print("\nApplying Text Cleaning...")
df["Cleaned_Text"] = df["Text"].apply(clean_text)

print("\nApplying Tokenization...")
# Text already clean, so split() is enough (word_tokenize bahut slow)
df["Tokens"] = df["Cleaned_Text"].str.split()

print("\nRemoving Stopwords...")
df["Filtered_Tokens"] = df["Tokens"].apply(
    lambda tokens: [w for w in tokens if w not in stop_words]
)

print("\nApplying Stemming...")
df["Stemmed_Text"] = df["Filtered_Tokens"].apply(
    lambda tokens: " ".join(stem_word(w) for w in tokens)
)

print("\nApplying Lemmatization...")
df["Lemmatized_Text"] = df["Filtered_Tokens"].apply(
    lambda tokens: " ".join(lemma_word(w) for w in tokens)
)

# ==========================================
# 8. TEXT LENGTH ANALYSIS
# ==========================================

df["Cleaned_Word_Count"] = df["Lemmatized_Text"].str.split().str.len()

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\nORIGINAL TEXT:")
print(df["Text"].iloc[0])

print("\nCLEANED TEXT:")
print(df["Cleaned_Text"].iloc[0])

print("\nTOKENIZED TEXT:")
print(df["Tokens"].iloc[0])

print("\nSTOPWORDS REMOVED:")
print(df["Filtered_Tokens"].iloc[0])

print("\nSTEMMED TEXT:")
print(df["Stemmed_Text"].iloc[0])

print("\nLEMMATIZED TEXT:")
print(df["Lemmatized_Text"].iloc[0])

# ==========================================
# 10. SAVE PROCESSED DATASET
# ==========================================

OUTPUT_PATH = os.path.join(OUTPUT_DIR, "reviews_text_processed.csv")

# List columns CSV re save kale slow ebang file bada hue, tenu drop kari save
df.drop(columns=["Tokens", "Filtered_Tokens"]).to_csv(
    OUTPUT_PATH, index=False
)

# ==========================================
# 11. SAVE REPORT
# ==========================================

REPORT_PATH = os.path.join(REPORT_DIR, "text_preprocessing_report.txt")

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("ADVANCED NLP PREPROCESSING REPORT\n")
    file.write("=" * 60)
    file.write(f"\nOriginal Shape: {df.shape}")
    file.write(f"\nProcessed Text Count: {df['Lemmatized_Text'].notna().sum()}")
    file.write(f"\nAverage Word Count: {df['Cleaned_Word_Count'].mean()}")
    file.write("\n\nSample Cleaned Text:\n")
    file.write(df["Lemmatized_Text"].iloc[0])

print("\nProcessed Dataset Saved Successfully!")
print("\nNLP Report Saved Successfully!")
print("\n" + "=" * 70)
print("TEXT PREPROCESSING COMPLETED!")
print("=" * 70)