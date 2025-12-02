# src/inference.py
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from src.config import MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURES_ORDER

class HeartDiseasePredictor:
    def __init__(self):
        print("Chargement du modèle...")
        self.model = load_model(MODEL_PATH)

        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)

        with open(ENCODERS_PATH, "rb") as f:
            self.encoders = pickle.load(f)

        self.features = FEATURES_ORDER
        print("Modèle chargé avec succès.")

    def predict(self, sample: dict):
        row = []
        for feat in self.features:
            val = sample.get(feat)

            if feat in self.encoders:
                val = self.encoders[feat].transform([str(val)])[0]

            row.append(val)

        arr = np.array(row).reshape(1, -1)
        arr = self.scaler.transform(arr)

        prob = float(self.model.predict(arr)[0][0])
        pred = int(prob >= 0.5)

        return {
            "prediction": pred,
            "risk_probability": round(prob, 3),
            "risk_level": "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.4 else "LOW"
        }
