"""Compare three classic models, then save the best one: python train.py"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from data import load

RESULTS = Path(__file__).parent / "results"
SEED = 42


def candidates() -> dict:
    def words(**extra):
        return TfidfVectorizer(sublinear_tf=True, min_df=2, **extra)

    return {
        "Naive Bayes (first version)": make_pipeline(
            TfidfVectorizer(stop_words="english", max_features=5000), MultinomialNB()
        ),
        "Logistic regression": make_pipeline(words(ngram_range=(1, 2)), LogisticRegression(max_iter=2000)),
        "Linear SVM": make_pipeline(words(ngram_range=(1, 2)), LinearSVC()),
    }


def split():
    texts, labels = load()
    return train_test_split(texts, labels, test_size=0.2, random_state=SEED, stratify=labels)


def main() -> None:
    x_train, x_test, y_train, y_test = split()
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models, rows = candidates(), []
    for name, model in models.items():
        cv = cross_val_score(model, x_train, y_train, cv=folds, n_jobs=-1)
        guess = model.fit(x_train, y_train).predict(x_test)
        rows.append({
            "model": name,
            "cv_accuracy": round(float(cv.mean()), 3),
            "cv_std": round(float(cv.std()), 3),
            "test_accuracy": round(accuracy_score(y_test, guess), 3),
            "test_f1": round(f1_score(y_test, guess), 3),
        })
        print(rows[-1])
    best = max(rows, key=lambda row: row["cv_accuracy"])["model"]
    print("Chosen by cross-validation:", best)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scores.json").write_text(json.dumps({"chosen": best, "models": rows}, indent=2))
    joblib.dump(models[best], RESULTS / "model.joblib")
    chart = ConfusionMatrixDisplay.from_predictions(
        y_test, models[best].predict(x_test), display_labels=["Negative", "Positive"], cmap="PuRd", colorbar=False
    )
    chart.ax_.set_title(f"{best}: 400 test reviews")
    chart.figure_.savefig(RESULTS / "confusion.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
