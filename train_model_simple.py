# train_model_simple.py
import os
import pandas as pd
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import save_model

os.makedirs("models", exist_ok=True)

print("1) Chargement des données")
df = pd.read_csv("data/raw/heart.csv")

# colonnes catégorielles
cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Séparation features/target
target_col = "HeartDisease"
X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Construire un MLP simple
input_dim = X_train.shape[1]
model = Sequential([
    Dense(64, activation="relu", input_shape=(input_dim,)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

print("2) Entraînement du modèle...")
model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=100,
    batch_size=32,
    callbacks=[es],
    verbose=2
)

# Sauvegardes
MODEL_PATH = "models/heart_model.h5"
SCALER_PATH = "models/scaler.pkl"
ENCODERS_PATH = "models/label_encoders.pkl"

save_model(model, MODEL_PATH)
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
with open(ENCODERS_PATH, "wb") as f:
    pickle.dump(encoders, f)

print("Modèle sauvegardé :", MODEL_PATH)
