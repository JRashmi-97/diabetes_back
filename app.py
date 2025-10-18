from flask import Flask, render_template, request
import joblib
import numpy as np
import json
import os

app = Flask(__name__)

# Load model & scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load model info (name + accuracy)
model_info = {}
if os.path.exists("model_info.json"):
    with open("model_info.json", "r") as f:
        model_info = json.load(f)

@app.route("/")
def home():
    model_name = model_info.get("model_name", "Unknown Model")
    accuracy = model_info.get("accuracy", "N/A")
    return render_template("index.html", model_name=model_name, accuracy=accuracy)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect form data
        data = [
            float(request.form["pregnancies"]),
            float(request.form["glucose"]),
            float(request.form["blood_pressure"]),
            float(request.form["skin_thickness"]),
            float(request.form["insulin"]),
            float(request.form["bmi"]),
            float(request.form["dpf"]),
            float(request.form["age"])
        ]

        # Scale and predict
        features_scaled = scaler.transform([data])
        prediction = model.predict(features_scaled)[0]

        result = "⚠️ High risk of Diabetes" if prediction == 1 else "✅ Low risk of Diabetes"

        return render_template("result.html", prediction=result)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
