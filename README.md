# Customer Review Sentiment Analysis

An end-to-end NLP and Machine Learning project that analyzes customer reviews and classifies their sentiment as **Positive**, **Neutral** or **Negative**, with an interactive **Streamlit** app for live predictions.

---

## Project Overview

The project covers the full data science workflow: loading and cleaning review data, exploratory analysis, text preprocessing, feature extraction (BoW and TF-IDF), training and comparing several classifiers, cross-validation, hyperparameter tuning, error analysis, topic modeling, and deployment of the best model as a web app.

## Objectives

- Analyze customer reviews and understand their structure.
- Clean and preprocess raw text for modeling.
- Extract features with Bag of Words and TF-IDF.
- Train and compare multiple classification models.
- Tune the best models and select the top performer.
- Analyze errors and discover topics in reviews.
- Deploy an interactive sentiment analysis app.

## Dataset

Customer reviews are stored in `data/raw/Reviews.csv` (Amazon Fine Food Reviews from Kaggle). The raw dataset is large and is **not included in this repository**. Download it from Kaggle and place `Reviews.csv` in `data/raw/` before running the pipeline.

## Technologies Used

| Area | Tools |
|------|-------|
| Language | Python |
| Data handling | NumPy, Pandas, SciPy |
| NLP | NLTK, Scikit-learn (TF-IDF, CountVectorizer, LDA) |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Model saving | Joblib |
| Deployment | Streamlit |

## NLP Techniques

- Text cleaning (lowercasing, contraction expansion, removal of HTML, URLs, emails, numbers and special characters)
- Tokenization
- Stopword removal (negations such as *not*, *no*, *never* are kept because they change sentiment)
- Stemming and lemmatization
- Bag of Words (BoW)
- TF-IDF
- Topic modeling with LDA

## Machine Learning Models

- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM
- Random Forest

Logistic Regression, Linear SVM and Multinomial Naive Bayes were also hyperparameter-tuned (saved as `*_best.pkl`), and the overall winner is saved as `best_sentiment_model.pkl`.

## Model Evaluation

- Accuracy, Precision, Recall, F1-Score
- Confusion matrices
- Cross-validation
- Hyperparameter tuning
- Error analysis (incorrect predictions and class-wise errors)
- Statistical analysis

## Project Structure

```
Customer_Review_Sentiment_Analysis/
│
├── data/
│   ├── raw/
│   │   └── Reviews.csv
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
│   ├── Logistic_Regression.pkl / Logistic_Regression_best.pkl
│   ├── Linear_SVM.pkl / Linear_SVM_best.pkl
│   ├── Multinomial_Naive_Bayes.pkl / Multinomial_Naive_Bayes_best.pkl
│   └── Random_Forest.pkl
│
├── notebooks/
│
├── outputs/
│   ├── figures/        # EDA charts, confusion matrices, comparison plots
│   └── reports/        # text and CSV reports for every stage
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

## Pipeline

Run the scripts from the project root in this order:

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `src/data_loading.py` | Load the raw reviews and inspect the dataset |
| 2 | `src/data_cleaning.py` | Clean the data and save `reviews_cleaned.csv` |
| 3 | `src/eda.py` | Exploratory analysis and charts |
| 4 | `src/text_preprocessing.py` | Clean, tokenize, stem and lemmatize text |
| 5 | `src/feature_extraction.py` | Build BoW and TF-IDF features and save vectorizers |
| 6 | `src/model_training.py` | Train the classifiers |
| 7 | `src/model_evaluation.py` | Evaluate each model |
| 8 | `src/model_comparison.py` | Compare model performance |
| 9 | `src/cross_validation.py` | Cross-validate the models |
| 10 | `src/hyperparameter_tuning.py` | Tune the best candidates |
| 11 | `src/best_model_selection.py` | Select and save the best model |
| 12 | `src/final_model_evaluation.py` | Final evaluation on the test set |
| 13 | `src/error_analysis.py` | Study misclassified reviews |
| 14 | `src/statistical_analysis.py` | Statistical tests and summaries |
| 15 | `src/topic_modeling.py` | Discover topics with LDA |

Example:

```
python src/text_preprocessing.py
```

## Installation

Clone the repository:

```
git clone https://github.com/your-username/Customer_Review_Sentiment_Analysis.git
cd Customer_Review_Sentiment_Analysis
```

Install the dependencies:

```
pip install -r requirements.txt
```

## Run the App

```
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

### App Features

- Enter any customer review and get an instant sentiment prediction.
- Choose between the saved models from a dropdown.
- See confidence scores for each sentiment class (for models that support probabilities).
- View the processed text that was sent to the model.
- The app automatically picks the vectorizer that matches the selected model.

## Results

Detailed results are saved in `outputs/`:

- `outputs/reports/final_model_metrics.csv` – final metrics of the best model
- `outputs/reports/model_comparison_results.csv` – comparison of all models
- `outputs/reports/cross_validation_results.csv` – cross-validation scores
- `outputs/reports/hyperparameter_tuning_results.csv` – tuning results
- `outputs/reports/topic_keywords.csv` – keywords for each LDA topic

![Model Performance Comparison](outputs/figures/model_performance_comparison.png)

![Final Confusion Matrix](outputs/figures/final_confusion_matrix.png)

## Future Improvements

- Fine-tune a transformer model such as BERT for higher accuracy.
- Deploy the app on Streamlit Community Cloud.
- Add batch prediction from an uploaded CSV file.

## Author

**Jyoti Ranjan Bhanja**


## License

This project is licensed under the MIT License.