import pandas as pd

# Load both CSVs
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

# Add labels
fake["label"] = "FAKE"
real["label"] = "REAL"

# Combine and shuffle
df = pd.concat([fake, real], axis=0)
df = df.sample(frac=1, random_state=42)

# Keep only necessary columns
df = df[["text", "label"]]

# Save to one CSV
df.to_csv("news.csv", index=False)
print(" Combined dataset saved as news.csv")
