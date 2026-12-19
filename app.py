
import os
import re
import joblib
import nltk
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from functools import lru_cache
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Review Sentiment Analyzer",
    page_icon="💬",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")


# ==========================================
# 3. NLTK RESOURCES
# ==========================================

@st.cache_resource
def load_nltk():

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4")
    ]

    for path, package in resources:

        try:
            nltk.data.find(path)

        except LookupError:
            nltk.download(package, quiet=True)

    stop_words = (
        set(stopwords.words("english"))
        - {"no", "nor", "not", "never"}
    )

    lemmatizer = WordNetLemmatizer()

    return stop_words, lemmatizer


STOP_WORDS, LEMMATIZER = load_nltk()


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not"
}


@lru_cache(maxsize=10000)
def lemma(word):

    return LEMMATIZER.lemmatize(word)


def preprocess(text):

    text = str(text).lower()

    for contraction, expansion in CONTRACTIONS.items():

        text = text.replace(contraction, expansion)

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    tokens = [
        word
        for word in text.split()
        if word not in STOP_WORDS
    ]

    return " ".join(
        lemma(word)
        for word in tokens
    )


# ==========================================
# 5. LOAD MODEL FILES
# ==========================================

def load_pickle(path):

    return joblib.load(path)


@st.cache_resource
def load_model_and_vectorizer():

    if not os.path.isdir(MODEL_DIR):

        raise FileNotFoundError(
            f"Models folder not found: {MODEL_DIR}"
        )

    model_files = [
        f for f in os.listdir(MODEL_DIR)
        if f.endswith(".pkl")
    ]

    vectorizer_files = [
        f for f in model_files
        if "vectorizer" in f.lower()
        or "vectoriser" in f.lower()
    ]

    model_candidates = [
        f for f in model_files
        if f not in vectorizer_files
        and "lda" not in f.lower()
    ]

    preferred = [
        f for f in model_candidates
        if "best_sentiment_model" in f.lower()
        or "best_model" in f.lower()
    ]

    if preferred:

        model_candidates = preferred

    if not model_candidates:

        raise FileNotFoundError(
            "No sentiment classification model found."
        )

    model_path = os.path.join(
        MODEL_DIR,
        sorted(model_candidates)[0]
    )

    model = load_pickle(model_path)

    vectorizer = None

    if vectorizer_files:

        vectorizer_path = os.path.join(
            MODEL_DIR,
            sorted(vectorizer_files)[0]
        )

        vectorizer = load_pickle(vectorizer_path)

    return model, vectorizer


try:

    model, vectorizer = load_model_and_vectorizer()

except Exception as error:

    st.error(f"Model Loading Error: {error}")
    st.stop()


IS_PIPELINE = hasattr(model, "named_steps")


# ==========================================
# 6. SENTIMENT PREDICTION
# ==========================================

LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


def format_label(prediction):

    if isinstance(prediction, str):

        return prediction.capitalize()

    try:

        return LABEL_MAP.get(
            int(prediction),
            str(prediction)
        )

    except Exception:

        return str(prediction)


def predict_sentiment(text):

    cleaned = preprocess(text)

    if not cleaned:

        raise ValueError(
            "Review contains no usable text."
        )

    features = (
        [cleaned]
        if IS_PIPELINE
        else vectorizer.transform([cleaned])
    )

    prediction = model.predict(features)[0]

    sentiment = format_label(prediction)

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(features)[0]

        confidence = float(max(probabilities))

    return sentiment, confidence, cleaned


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Dashboard Settings")

st.sidebar.success("Model Loaded Successfully")

st.sidebar.write(
    f"Model: `{type(model).__name__}`"
)

st.sidebar.write(
    "Vectorizer: "
    + (
        "Built-in Pipeline"
        if IS_PIPELINE
        else "Loaded"
        if vectorizer is not None
        else "Not Found"
    )
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Customer Review Sentiment Analysis"
)


# ==========================================
# 8. MAIN DASHBOARD
# ==========================================

st.title("💬 Customer Review Sentiment Analyzer")

st.write(
    "Analyze customer opinions using "
    "Machine Learning and Natural Language Processing."
)

st.markdown("---")


# ==========================================
# 9. DASHBOARD TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "Single Review Prediction",
    "Batch CSV Prediction",
    "Project Information"
])


# ==========================================
# TAB 1: SINGLE PREDICTION
# ==========================================

with tab1:

    st.subheader("Analyze Customer Review")

    review = st.text_area(
        "Enter a Review",
        height=150,
        placeholder="Enter your customer review here..."
    )

    if st.button(
        "Analyze Sentiment",
        type="primary",
        key="single_prediction"
    ):

        if not review.strip():

            st.warning("Please enter a review.")

        elif not IS_PIPELINE and vectorizer is None:

            st.error("Vectorizer not available.")

        else:

            try:

                sentiment, confidence, cleaned = (
                    predict_sentiment(review)
                )

                st.markdown("### Prediction Result")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Sentiment",
                        sentiment
                    )

                with col2:

                    if confidence is not None:

                        st.metric(
                            "Confidence Score",
                            f"{confidence * 100:.2f}%"
                        )

                    else:

                        st.metric(
                            "Confidence Score",
                            "Not Supported"
                        )

                st.success(
                    f"Sentiment: {sentiment}"
                )

                with st.expander(
                    "View Processed Text"
                ):

                    st.write(cleaned)

            except Exception as error:

                st.error(str(error))


# ==========================================
# TAB 2: BATCH PREDICTION
# ==========================================

with tab2:

    st.subheader("Batch Customer Review Analysis")

    uploaded_file = st.file_uploader(
        "Upload Customer Review CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            st.write("Dataset Preview")

            st.dataframe(
                batch_df.head()
            )

            text_column = st.selectbox(
                "Select Review Column",
                batch_df.columns
            )

            if st.button(
                "Predict All Reviews",
                type="primary"
            ):

                results = []

                progress = st.progress(0)

                total = len(batch_df)

                for index, text in enumerate(
                    batch_df[text_column]
                ):

                    try:

                        sentiment, confidence, cleaned = (
                            predict_sentiment(text)
                        )

                        results.append({

                            "Original_Review": text,

                            "Processed_Text": cleaned,

                            "Predicted_Sentiment": sentiment,

                            "Confidence": confidence

                        })

                    except Exception:

                        results.append({

                            "Original_Review": text,

                            "Processed_Text": "",

                            "Predicted_Sentiment": "Error",

                            "Confidence": None

                        })

                    progress.progress(
                        (index + 1) / total
                    )

                result_df = pd.DataFrame(results)

                st.success(
                    "Batch Prediction Completed!"
                )

                st.dataframe(
                    result_df.head(20),
                    use_container_width=True
                )

                csv_data = result_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )

                valid_results = result_df[
                    result_df["Predicted_Sentiment"] != "Error"
                ]

                if not valid_results.empty:

                    st.subheader(
                        "Sentiment Distribution"
                    )

                    counts = valid_results[
                        "Predicted_Sentiment"
                    ].value_counts()

                    fig, ax = plt.subplots(
                        figsize=(8, 5)
                    )

                    counts.plot(
                        kind="bar",
                        ax=ax
                    )

                    ax.set_xlabel("Sentiment")

                    ax.set_ylabel("Number of Reviews")

                    ax.set_title(
                        "Customer Sentiment Distribution"
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

        except Exception as error:

            st.error(
                f"CSV Processing Error: {error}"
            )


# ==========================================
# TAB 3: PROJECT INFORMATION
# ==========================================

with tab3:

    st.subheader("Project Overview")

    st.write(
        """
        Customer Review Sentiment Analysis is an
        NLP-based Machine Learning project.

        It classifies customer reviews into
        sentiment categories.
        """
    )

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - NumPy
    - Pandas
    - Scikit-learn
    - NLTK
    - NLP
    - TF-IDF
    - Machine Learning
    - Latent Dirichlet Allocation
    - Streamlit
    """)

    st.markdown("### Project Features")

    st.write("""
    - Text Preprocessing
    - Sentiment Classification
    - Confidence Estimation
    - Batch Prediction
    - Topic Modeling
    - Data Visualization
    """)


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Customer Review Sentiment Analysis | "
    "Machine Learning & NLP | Built with Streamlit"
)