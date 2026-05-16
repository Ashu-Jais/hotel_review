# Hotel Review Sentiment Analysis using NLP and Machine Learning

## Project Overview

This project focuses on analyzing hotel reviews using Natural Language Processing (NLP) and Machine Learning techniques to classify customer sentiment into:

- Positive
- Neutral
- Negative

The system processes hotel review text, performs NLP preprocessing, converts text into numerical features using TF-IDF vectorization, and trains machine learning models for sentiment classification.

---

# Dataset Information

The dataset contains hotel reviews collected from multiple hotel locations.

## Features

| Column | Description |
|---|---|
| Index | Unique review identifier |
| Name | Hotel name |
| Area | Hotel location |
| Review_Date | Date of review |
| Rating_attribute | Hotel aspect being rated |
| Rating(Out of 10) | Numerical hotel rating |
| Review_Text | Customer review text |

---

# Problem Statement

The objective of this project is to:

- Analyze customer hotel reviews
- Predict customer sentiment from review text
- Compare multiple machine learning models
- Improve customer experience analysis using NLP

---

# Project Workflow

```text
Raw Hotel Reviews
        ↓
Data Cleaning
        ↓
Text Preprocessing
        ↓
Sentiment Label Generation
        ↓
TF-IDF Vectorization
        ↓
Machine Learning Models
        ↓
Evaluation & Comparison
        ↓
Sentiment Prediction
```

---

# Technologies Used

## Programming Language
- Python

## Libraries
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- XGBoost
- Joblib

---

# NLP Preprocessing Performed

The following preprocessing steps were applied:

- Lowercasing
- URL removal
- HTML tag removal
- Punctuation removal
- Number removal
- Tokenization
- Stopword removal
- Lemmatization

### Example

#### Original Review
```text
"The hotel room was very clean and the staff was amazing!"
```

#### Cleaned Review
```text
hotel room clean staff amazing
```

---

# Sentiment Labeling

Ratings were converted into sentiment labels:

| Rating Range | Sentiment |
|---|---|
| 7 – 10 | Positive |
| 4 – 6 | Neutral |
| 0 – 3 | Negative |

---

# Feature Engineering

TF-IDF Vectorization was used to convert textual reviews into numerical feature vectors.

## TF-IDF Configuration

```python
TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,3),
    min_df=2,
    max_df=0.90,
    sublinear_tf=True
)
```

---

# Models Trained

## 1. Logistic Regression
- Balanced class weighting
- Multiclass sentiment classification

## 2. XGBoost Classifier
- Gradient boosting-based classification
- Compared against Logistic Regression

---

# Model Performance

## Logistic Regression

| Metric | Score |
|---|---|
| Accuracy | 77.34% |
| Weighted F1-Score | 0.78 |

---

## XGBoost

| Metric | Score |
|---|---|
| Accuracy | 80.12% |
| Weighted F1-Score | 0.78 |

---

# Evaluation Metrics

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

# Sample Predictions

| Review | Predicted Sentiment |
|---|---|
| "The room was clean and staff was friendly." | Positive |
| "The food quality was poor and service was slow." | Negative |
| "The stay was average and location was decent." | Neutral |

---

# Key Learnings

- NLP preprocessing significantly improves text quality
- TF-IDF performs strongly for classical NLP tasks
- Logistic Regression provides balanced sentiment classification
- XGBoost improves overall accuracy
- Neutral sentiment classification remains challenging due to overlapping sentiment patterns

---

# Future Improvements

- Fine-tuning BERT/DistilBERT
- Aspect-Based Sentiment Analysis
- Hyperparameter optimization using Optuna
- Streamlit deployment
- Hotel recommendation system
- Topic modeling using BERTopic/LDA

---

# How to Run the Project

## Clone Repository

```bash
git clone <repository_link>
cd hotel-review-sentiment-analysis
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Training Notebook

```bash
jupyter notebook
```

---

# Project Structure

```text
hotel-review-sentiment-analysis/
│
├── data/
├── notebooks/
├── models/
├── app/
├── requirements.txt
├── README.md
└── sentiment_model.pkl
```

---

# Author

## Ashutosh jaiswal
