import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
import joblib

# 1. Load your dataset
df = pd.read_csv("news.csv")  # or your actual path
X = df["text"]
y = df["label"]

# 2. TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_vectorized = vectorizer.fit_transform(X)

# 3. ML Model
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_vectorized, y)

# 4. Save both the trained model and vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print(" ML model and vectorizer saved successfully.")
