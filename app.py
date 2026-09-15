from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "customer_churn_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "encoders.pkl")

with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

loaded_model = model_data["model"]
feature_names = model_data["features_names"]

with open(ENCODER_PATH, "rb") as f:
    encoders = pickle.load(f)

print("Model and encoders loaded successfully.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        raw = request.get_json(force=True)
        raw["SeniorCitizen"] = int(raw.get("SeniorCitizen", 0))
        raw["tenure"] = int(raw.get("tenure", 0))
        raw["MonthlyCharges"] = float(raw.get("MonthlyCharges", 0))
        raw["TotalCharges"] = float(raw.get("TotalCharges", 0))

        input_df = pd.DataFrame([raw])

        for col, encoder in encoders.items():
            if col in input_df.columns:
                input_df[col] = encoder.transform(input_df[col])

        input_df = input_df[feature_names]

        prediction = loaded_model.predict(input_df)[0]
        proba = loaded_model.predict_proba(input_df)[0]
        churn_prob = round(float(proba[1]) * 100, 1)

        if churn_prob < 30:
            risk = "Low"
        elif churn_prob < 60:
            risk = "Medium"
        else:
            risk = "High"

        return jsonify({
            "prediction": int(prediction),
            "churn_label": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": churn_prob,
            "no_churn_probability": round(float(proba[0]) * 100, 1),
            "risk_level": risk
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
