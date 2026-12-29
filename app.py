
import pandas as pd
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Dataset load
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

# Labels
fake["label"] = 0
real["label"] = 1

# Combine dataset
data = pd.concat([fake, real], ignore_index=True)

# Missing values handle
data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

# Title + News body combine
data["content"] = data["title"] + " " + data["text"]

# Remove empty rows
data = data[data["content"].str.strip() != ""]

X = data["content"]
y = data["label"]

print("Label Distribution:")
print(y.value_counts())

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    min_df=2,
    ngram_range=(1, 2),
    max_features=50000
)

X = vectorizer.fit_transform(X)

# Split raw text before fitting TF-IDF

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit vectorizer only on training data

X_train_vectorized = vectorizer.fit_transform(X_train)

# Transform test data using the same vectorizer

X_test_vectorized = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_vectorized, y_train)

predictions = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)
print(classification_report(y_test, predictions))

# Save model and vectorizer

with open("model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel trained successfully!")
print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Test known Fake and Real examples
fake_sample = data[data["label"] == 0]["content"].iloc[0]
real_sample = data[data["label"] == 1]["content"].iloc[0]

print("\nFake sample prediction:", model.predict(
    vectorizer.transform([fake_sample])
)[0])

print("Real sample prediction:", model.predict(
    vectorizer.transform([real_sample])
)[0])

# Save model and vectorizer
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

with open(model_path, "wb") as f:
    pickle.dump((model, vectorizer), f)

print("\nModel and vectorizer saved successfully!")

