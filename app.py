import os
import pickle
import warnings

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn.pkl")

# Class labels the model predicts (0 / 1). Change the text if your model means something else.
CLASS_LABELS = {0: "Not Placed", 1: "Placed"}

# Input features, in the exact order the model was trained on.
FEATURES = ["cgpa", "iq"]

app = Flask(__name__)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


def run_prediction(cgpa: float, iq: float) -> dict:
    X = pd.DataFrame([[cgpa, iq]], columns=FEATURES)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    classes = [int(c) for c in model.classes_]
    return {
        "prediction": pred,
        "label": CLASS_LABELS.get(pred, str(pred)),
        "confidence": round(float(proba[classes.index(pred)]) * 100, 1),
        "probabilities": {
            CLASS_LABELS.get(c, str(c)): round(float(p) * 100, 1)
            for c, p in zip(classes, proba)
        },
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        cgpa = float(data.get("cgpa"))
        iq = float(data.get("iq"))
    except (TypeError, ValueError):
        return jsonify({"error": "Please enter valid numbers for CGPA and IQ."}), 400

    if not (0 <= cgpa <= 10):
        return jsonify({"error": "CGPA must be between 0 and 10."}), 400
    if not (0 < iq <= 300):
        return jsonify({"error": "IQ must be between 1 and 300."}), 400

    return jsonify(run_prediction(cgpa, iq))


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
