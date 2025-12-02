# src/api/app.py
from flask import Flask, request, jsonify
import logging
from src.inference import HeartDiseasePredictor
from pydantic import BaseModel, ValidationError

class HeartDiseaseInput(BaseModel):
    Age: int
    Sex: str
    ChestPainType: str
    RestingBP: int
    Cholesterol: int
    FastingBS: int
    RestingECG: str
    MaxHR: int
    ExerciseAngina: str
    Oldpeak: float
    ST_Slope: str

app = Flask(__name__)
predictor = HeartDiseasePredictor()

logging.basicConfig(
    filename='logs/app.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

@app.route("/")
def home():
    return {"message": "Heart Disease Prediction API", "status": "running"}

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = HeartDiseaseInput(**request.json)
        result = predictor.predict(data.dict())
        logging.info(f"Prediction: {result}")
        return jsonify(result)

    except ValidationError as e:
        return jsonify({"error": str(e)}), 400

    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
