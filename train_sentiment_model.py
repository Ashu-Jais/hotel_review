from __future__ import annotations

import html
import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATA_PATH = Path("data/hotel_reviews.csv")
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "hotel_sentiment_linearsvc.joblib"

TEXT_COL = "Review_Text"
TITLE_COL = "Rating_attribute"
RATING_COL = "Rating(Out of 10)"
TARGET_COL = "Sentiment"
COMBINED_TEXT_COL = "Combined_Text"
CLEAN_REVIEW_COL = "Clean_Review_Text"

BASE_TFIDF_PARAMS = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 2,
}

IMPROVED_TFIDF_PARAMS = {
    "max_features": 15000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
}

SENTIMENT_ORDER = ["Negative", "Neutral", "Positive"]

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)


def download_nltk_resources() -> None:
    for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(resource, quiet=True)


def sentiment_label(rating: float) -> str:
    if rating >= 7:
        return "Positive"
    if rating >= 4:
        return "Neutral"
    return "Negative"


def build_cleaner():
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    def clean_text(text: str) -> str:
        if pd.isna(text):
            return ""
        text = html.unescape(str(text).lower())
        text = re.sub(r"<[^>]+>", " ", text)
        text = EMOJI_PATTERN.sub(" ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = word_tokenize(text)
        cleaned_tokens = [
            lemmatizer.lemmatize(token)
            for token in tokens
            if token not in stop_words and len(token) > 2
        ]
        return " ".join(cleaned_tokens)

    return clean_text


def load_and_prepare_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    clean_text = build_cleaner()

    df[TEXT_COL] = df[TEXT_COL].fillna("")
    df[TITLE_COL] = df[TITLE_COL].fillna("")
    df[TARGET_COL] = df[RATING_COL].apply(sentiment_label)
    df[CLEAN_REVIEW_COL] = df[TEXT_COL].apply(clean_text)
    df[COMBINED_TEXT_COL] = (
        df[TITLE_COL].apply(clean_text) + " " + df[CLEAN_REVIEW_COL]
    ).str.strip()
    return df


def build_experiments() -> dict[str, Pipeline]:
    return {
        "Review only + Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**BASE_TFIDF_PARAMS)),
                (
                    "clf",
                    LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced"),
                ),
            ]
        ),
        "Review only + Random Forest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**BASE_TFIDF_PARAMS)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=42,
                        n_jobs=-1,
                        class_weight="balanced_subsample",
                    ),
                ),
            ]
        ),
        "Combined text + Logistic Regression": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2),
                ),
                (
                    "clf",
                    LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced"),
                ),
            ]
        ),
        "Combined text + Random Forest": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(max_features=7000, ngram_range=(1, 2), min_df=2),
                ),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=500,
                        random_state=42,
                        n_jobs=-1,
                        class_weight="balanced_subsample",
                    ),
                ),
            ]
        ),
        "Combined text + LinearSVC": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**IMPROVED_TFIDF_PARAMS)),
                ("clf", LinearSVC(C=0.5, class_weight="balanced")),
            ]
        ),
    }


def evaluate_models(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, Pipeline, pd.Series, pd.Series]:
    y = df[TARGET_COL].astype(str)
    X_review = df[CLEAN_REVIEW_COL]
    X_combined = df[COMBINED_TEXT_COL]

    X_train_review, X_test_review, y_train, y_test = train_test_split(
        X_review,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train_combined = df.loc[X_train_review.index, COMBINED_TEXT_COL]
    X_test_combined = df.loc[X_test_review.index, COMBINED_TEXT_COL]

    rows: list[dict[str, object]] = []
    trained_models: dict[str, Pipeline] = {}
    test_inputs: dict[str, pd.Series] = {}

    for name, pipeline in build_experiments().items():
        if "Combined text" in name:
            input_train, input_test = X_train_combined, X_test_combined
        else:
            input_train, input_test = X_train_review, X_test_review

        pipeline.fit(input_train, y_train)
        predictions = pipeline.predict(input_test)
        trained_models[name] = pipeline
        test_inputs[name] = input_test
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Macro F1": f1_score(y_test, predictions, average="macro"),
                "Weighted F1": f1_score(y_test, predictions, average="weighted"),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(
        ["Accuracy", "Weighted F1"], ascending=False
    )
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    best_input_test = test_inputs[best_model_name]
    return results_df, best_model, best_input_test, y_test


def main() -> None:
    download_nltk_resources()
    df = load_and_prepare_data(DATA_PATH)
    results_df, best_model, X_test, y_test = evaluate_models(df)
    predictions = best_model.predict(X_test)

    print("\nModel comparison:\n")
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nBest model:")
    print(results_df.iloc[0]["Model"])

    print("\nClassification report:\n")
    print(classification_report(y_test, predictions, labels=SENTIMENT_ORDER, digits=4))

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
