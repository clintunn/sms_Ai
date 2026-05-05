import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# LOAD DATA

df = pd.read_csv("data/cleaned_dataset.csv")

print("Dataset loaded:", df.shape)

# SPLIT DATA

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF VECTORIZATION

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000  # limits vocab size (important)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# MODEL TRAINING

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# PREDICTION

y_pred = model.predict(X_test_tfidf)

# EVALUATION

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\n✅ Accuracy:", accuracy)
print("\n📊 Classification Report:\n")
print(report)
print("\n🧱 Confusion Matrix:\n")
print(conf_matrix)

# SAVE MODEL AND EVALUATION REPORT

Path("model").mkdir(parents=True, exist_ok=True)
joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

report_lines = [
    "Model Evaluation Report",
    "=" * 40,
    f"Accuracy: {accuracy}\n",
    "Classification Report:",
    report,
    "\nConfusion Matrix:",
    str(conf_matrix),
]
Path("model/evaluation_report.txt").write_text("\n".join(report_lines))

print("\n✅ Model and vectorizer saved!")
print("✅ Evaluation report saved to model/evaluation_report.txt")