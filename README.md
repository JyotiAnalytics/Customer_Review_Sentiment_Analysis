<h1 align="center">
  &#x1F680; Customer Review Sentiment Analysis
</h1>

<h3 align="center">
  End-to-End NLP & Machine Learning Project
</h3>

<p align="center">
  Transforming Customer Reviews into Actionable Business Insights using Python, NLP and Machine Learning.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/NLP-Text%20Processing-orange" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-green" />
  <img src="https://img.shields.io/badge/Deployment-Streamlit-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

---

## &#x1F4CC; Project Overview

Customer Review Sentiment Analysis is an end-to-end Natural Language Processing (NLP) and Machine Learning project designed to analyze customer feedback and classify reviews into three sentiment categories:

- &#x1F60A; **Positive**
- &#x1F610; **Neutral**
- &#x1F61E; **Negative**

This project transforms unstructured customer reviews into meaningful insights using NLP techniques, feature engineering, Machine Learning algorithms, and an interactive Streamlit application.

It covers the complete Data Science workflow, from raw data collection and preprocessing to model evaluation and deployment.

---

## &#x1F3AF; Project Objectives

- &#x1F4CA; Analyze customer reviews and understand customer opinions.
- &#x1F9F9; Clean and preprocess unstructured text data.
- &#x1F524; Apply NLP techniques for text processing.
- &#x2699;&#xFE0F; Extract features using Bag of Words and TF-IDF.
- &#x1F916; Train and compare multiple Machine Learning algorithms.
- &#x1F4C8; Evaluate models using performance metrics.
- &#x1F50D; Perform cross-validation and hyperparameter tuning.
- &#x1F3C6; Select the best-performing sentiment classification model.
- &#x1F9E0; Discover hidden customer review patterns using Topic Modeling.
- &#x1F310; Deploy an interactive sentiment prediction application.

---

## &#x1F4C2; Dataset Information

**Dataset:** Amazon Fine Food Reviews

**Source:** Kaggle

**File:** `Reviews.csv`

The dataset contains customer reviews and ratings for food products purchased on Amazon.

The raw dataset is not included in this repository because of its large size.

Download the dataset from Kaggle and place it inside:

```text
data/
└── raw/
    └── Reviews.csv
```

---

## &#x1F6E0;&#xFE0F; Technologies & Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | NumPy, Pandas |
| Data Analysis | Pandas, Statistical Analysis |
| Data Visualization | Matplotlib, Seaborn |
| Natural Language Processing | NLTK |
| Feature Extraction | CountVectorizer, TF-IDF |
| Machine Learning | Scikit-learn |
| Classification Algorithms | Logistic Regression, Naive Bayes, Linear SVM, Random Forest |
| Topic Modeling | Latent Dirichlet Allocation (LDA) |
| Model Optimization | Cross-Validation, GridSearchCV |
| Model Persistence | Joblib |
| Deployment | Streamlit |
| Version Control | Git, GitHub |

---

## &#x1F9E0; NLP Techniques Implemented

The project applies several text-processing techniques:

1. Lowercasing and text normalization.
2. Contraction expansion.
3. HTML tag removal.
4. URL and email removal.
5. Special character and noise removal.
6. Tokenization.
7. Stopword removal while preserving important negations.
8. Stemming.
9. Lemmatization.
10. Bag of Words (BoW).
11. Term Frequency-Inverse Document Frequency (TF-IDF).

---

## &#x1F916; Machine Learning Algorithms

Four classification algorithms were implemented and evaluated.

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Sentiment classification |
| Multinomial Naive Bayes | Probabilistic text classification |
| Linear Support Vector Machine | High-dimensional text classification |
| Random Forest | Ensemble classification |

### &#x2699;&#xFE0F; Model Optimization

- Cross-validation for model reliability.
- Hyperparameter tuning for candidate models.
- Performance comparison across algorithms.
- Automated best-model selection.
- Final model evaluation on the test dataset.

---

## &#x1F4CA; Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Cross-Validation Scores
- Classification Report

### &#x1F50D; Additional Analysis

- Error Analysis
- Class-wise Prediction Errors
- Statistical Analysis
- Model Performance Comparison

Detailed evaluation reports are stored in `outputs/reports/`.

---

## &#x1F4C8; Project Visualizations

### &#x1F3C6; Model Performance Comparison

![Model Performance Comparison](outputs/figures/model_performance_comparison.png)

### &#x1F3AF; Final Confusion Matrix

![Final Confusion Matrix](outputs/figures/final_confusion_matrix.png)

---

## &#x1F9E0; Topic Modeling

Implemented **Latent Dirichlet Allocation (LDA)** to discover hidden topics and frequently occurring patterns in customer reviews.

This helps identify:

- Common customer concerns.
- Product experiences.
- Frequently discussed review themes.
- Hidden patterns in customer feedback.

---

## &#x1F310; Interactive Streamlit Application

The project includes an interactive web application for real-time sentiment prediction.

### &#x2728; Application Features

- &#x1F4DD; Enter customer reviews for instant predictions.
- &#x1F916; Select different trained Machine Learning models.
- &#x1F4CA; View sentiment confidence scores where supported.
- &#x1F50D; Display preprocessed review text.
- &#x2699;&#xFE0F; Automatically select the appropriate feature vectorizer.
- &#x1F3AF; Classify reviews into Positive, Neutral, and Negative categories.

### &#x25B6;&#xFE0F; Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## &#x1F4C1; Project Structure

```text
Customer_Review_Sentiment_Analysis/
│
├── data/
│   ├── raw/
│   │   └── Reviews.csv
│   │
│   └── processed/
│       ├── features/
│       ├── reviews_cleaned.csv
│       └── reviews_text_processed.csv
│
├── models/
│   ├── best_sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── bow_vectorizer.pkl
│   ├── topic_vectorizer.pkl
│   ├── lda_topic_model.pkl
│   └── trained_model_files/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   └── reports/
│
├── src/
│   ├── data_loading.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── text_preprocessing.py
│   ├── feature_extraction.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_comparison.py
│   ├── cross_validation.py
│   ├── hyperparameter_tuning.py
│   ├── best_model_selection.py
│   ├── final_model_evaluation.py
│   ├── error_analysis.py
│   ├── statistical_analysis.py
│   └── topic_modeling.py
│
├── app.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## &#x2699;&#xFE0F; Installation & Setup

### 1. &#x1F4E5; Clone the Repository

```bash
git clone https://github.com/JyotiAnalytics/Customer_Review_Sentiment_Analysis.git
```

### 2. &#x1F4C2; Navigate to Project Directory

```bash
cd Customer_Review_Sentiment_Analysis
```

### 3. &#x1F4E6; Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. &#x1F4C4; Download Dataset

Download Amazon Fine Food Reviews from Kaggle and place `Reviews.csv` inside `data/raw/`.

### 5. &#x1F680; Execute the Project Pipeline

Run the scripts from the project root in the following order:

| Step | Script | Description |
|---|---|---|
| 1 | `data_loading.py` | Load and inspect dataset |
| 2 | `data_cleaning.py` | Clean raw data |
| 3 | `eda.py` | Exploratory Data Analysis |
| 4 | `text_preprocessing.py` | NLP text preprocessing |
| 5 | `feature_extraction.py` | BoW and TF-IDF extraction |
| 6 | `model_training.py` | Train ML models |
| 7 | `model_evaluation.py` | Evaluate models |
| 8 | `model_comparison.py` | Compare models |
| 9 | `cross_validation.py` | Cross-validation |
| 10 | `hyperparameter_tuning.py` | Optimize models |
| 11 | `best_model_selection.py` | Select best model |
| 12 | `final_model_evaluation.py` | Final evaluation |
| 13 | `error_analysis.py` | Analyze incorrect predictions |
| 14 | `statistical_analysis.py` | Statistical analysis |
| 15 | `topic_modeling.py` | LDA Topic Modeling |

Example:

```bash
python src/data_loading.py
```

---

## &#x1F4DD; Generated Reports

The project generates reports and visualizations automatically.

| File | Description |
|---|---|
| `final_model_metrics.csv` | Final model evaluation |
| `model_comparison_results.csv` | Model comparison |
| `cross_validation_results.csv` | Cross-validation results |
| `hyperparameter_tuning_results.csv` | Hyperparameter tuning |
| `topic_keywords.csv` | Extracted LDA topic keywords |

Location:

```text
outputs/reports/
```

---

## &#x1F680; Future Improvements

- &#x1F525; Implement advanced Transformer models such as BERT.
- &#x2601;&#xFE0F; Deploy the application using Streamlit Community Cloud.
- &#x1F4C2; Add batch sentiment prediction using CSV uploads.
- &#x1F4CA; Develop an interactive customer feedback dashboard.
- &#x1F3AF; Improve model performance through advanced NLP techniques.

---

## &#x1F468;&#x200D;&#x1F4BB; Author

<h3>Jyoti Ranjan Bhanja</h3>

**Aspiring Data Scientist | Python | SQL | Machine Learning | NLP | Data Analytics**

&#x1F517; **GitHub:** [JyotiAnalytics](https://github.com/JyotiAnalytics)

&#x1F4BB; **Project Repository:** [Customer Review Sentiment Analysis](https://github.com/JyotiAnalytics/Customer_Review_Sentiment_Analysis)

---

## &#x1F4DC; License

This project is licensed under the **MIT License**.

---

<p align="center">
  <b>&#x2B50; If you find this project interesting, consider giving it a star!</b>
  <br><br>
  <b>&#x1F680; Built with Python, NLP & Machine Learning.</b>
  <br><br>
  Transforming Customer Feedback into Meaningful Insights!
</p>
