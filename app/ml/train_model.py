
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 1. Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset" / "nlp_processed_resumes.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["Cleaned_Resume", "Category"])

df["Cleaned_Resume"] = df["Cleaned_Resume"].astype(str)
df["Category"] = df["Category"].astype(str)

df = df[
    (df["Cleaned_Resume"].str.strip() != "") &
    (df["Category"].str.strip() != "")
].reset_index(drop=True)

X = df["Cleaned_Resume"]
y = df["Category"]

print("Dataset shape:", df.shape)
print("Number of categories:", y.nunique())

# 3. Check minimum class samples
class_counts = y.value_counts()

if class_counts.min() < 3:
    raise ValueError(
        "Some categories have fewer than 3 samples. "
        "Review rare categories before stratified splitting."
    )

# 4. Split: 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# 5. Define algorithms
algorithms = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        C=2.0,
        class_weight="balanced",
        random_state=42
    ),

    "Naive Bayes": MultinomialNB(
        alpha=0.5
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# 6. Train and evaluate on validation set
trained_models = {}
results = []

for name, algorithm in algorithms.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=20000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )
        ),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    trained_models[name] = pipeline

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(f1, 4))


# 7. Compare validation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    MODEL_DIR / "validation_model_comparison.csv",
    index=False
)

# 8. Select best model using validation macro F1
best_name = results_df.iloc[0]["Algorithm"]

best_model = trained_models[best_name]

print("\nBest model:", best_name)

# 9. Evaluate selected model on untouched test data
test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test, test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

print("\nFINAL TEST PERFORMANCE")
print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1 Score:", round(test_f1, 4))

# 10. Detailed classification report
report = classification_report(
    y_test,
    test_predictions,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    MODEL_DIR / "classification_report.txt",
    "w"
) as file:
    file.write(report)

# 11. Confusion matrix
labels = sorted(y_test.unique())

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

plt.figure(figsize=(16, 13))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    MODEL_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

# 12. Save best model
joblib.dump(
    best_model,
    MODEL_DIR / "best_resume_classifier.joblib"
)

# 13. Save metadata
metadata = {
    "best_algorithm": best_name,
    "test_accuracy": float(test_accuracy),
    "test_precision_macro": float(test_precision),
    "test_recall_macro": float(test_recall),
    "test_f1_macro": float(test_f1),
    "categories": sorted(y.unique())
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\nTraining completed successfully!")
print("Best model saved!")
