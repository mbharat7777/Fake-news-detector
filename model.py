# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os

print("🔄 Loading datasets...")
fake_df = pd.read_csv(os.path.join("datasets", "Fake.csv"))
true_df = pd.read_csv(os.path.join("datasets", "True.csv"))
print(f"✅ Fake.csv shape: {fake_df.shape}")
print(f"✅ True.csv shape: {true_df.shape}")

assert 'text' in fake_df.columns, "Fake.csv must have a 'text' column"
assert 'text' in true_df.columns, "True.csv must have a 'text' column"

fake_df["label"] = "FAKE"
true_df["label"] = "REAL"

df = pd.concat([fake_df, true_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"🔄 Combined dataset shape: {df.shape}")
print(f"🔄 Label counts:\n{df['label'].value_counts()}")
print(df['label'].value_counts())

X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"🔄 Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
tfidf_train = vectorizer.fit_transform(X_train)
tfidf_test = vectorizer.transform(X_test)
print(f"🔬 TF-IDF train shape: {tfidf_train.shape}, TF-IDF test shape: {tfidf_test.shape}")

model = PassiveAggressiveClassifier(max_iter=100, random_state=42)
model.fit(tfidf_train, y_train)
print("✅ Model trained.")

y_pred = model.predict(tfidf_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("✅ Model and vectorizer saved.")
