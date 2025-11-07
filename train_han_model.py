import os
import pandas as pd
import numpy as np
import joblib
import pickle

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Embedding, GRU, Bidirectional, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

from attention_layer import Attention  # Custom attention layer


# Paths for HAN model and tokenizer
HAN_MODEL_PATH = "han_model.keras"
HAN_TOKENIZER_PATH = "han_tokenizer.pkl"

# Load HAN model if it exists
han_model = None
han_tokenizer = None

if os.path.exists(HAN_MODEL_PATH) and os.path.exists(HAN_TOKENIZER_PATH):
    try:
        han_model = load_model(HAN_MODEL_PATH, custom_objects={"Attention": Attention})
        with open(HAN_TOKENIZER_PATH, "rb") as f:
            han_tokenizer = pickle.load(f)
        print("HAN model and tokenizer loaded successfully!")
    except Exception as e:
        print("Failed to load HAN model, will use ML model only.")
        print(e)
else:
    print("HAN model or tokenizer not found. Will use ML model only.")


# Load and prepare dataset

print("Loading dataset...")
df = pd.read_csv("news.csv")

# Map labels to 0/1 and ensure all text is string
df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})
df['text'] = df['text'].astype(str)

# Tokenize the text
print("Tokenizing text...")
tokenizer = Tokenizer(num_words=50000, oov_token="<OOV>")
tokenizer.fit_on_texts(df['text'])

# Convert text to sequences and pad
X = tokenizer.texts_to_sequences(df['text'])
X = pad_sequences(X, maxlen=500)
y = df['label'].values

# Save tokenizer for later
joblib.dump(tokenizer, HAN_TOKENIZER_PATH)
print("Tokenizer saved as", HAN_TOKENIZER_PATH)

# Split dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# Build HAN-like model

print("Building model...")
inputs = Input(shape=(500,))
x = Embedding(input_dim=50000, output_dim=128)(inputs)
x = Bidirectional(GRU(64, return_sequences=True))(x)
x = Attention()(x)
outputs = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])


# Train the model

print("Training model...")
history = model.fit(
    X_train, y_train,
    batch_size=64,
    epochs=2,
    validation_split=0.1
)


# Save the trained model
print("Saving HAN model...")
model.save(HAN_MODEL_PATH, save_format="keras")
print("HAN model saved as", HAN_MODEL_PATH)
print("Training complete!")
