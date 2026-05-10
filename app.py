from flask import Flask, request, render_template, jsonify
import pickle
import pandas as pd
import numpy as np 
import os

app = Flask(__name__)

# Load the trained pipeline (preprocessor + GradientBoostingRegressor)
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)

# Valid categories for company_type (from OrdinalEncoder training)
COMPANY_TYPES = ["Startup", "Mid-size", "MNC", "Top Tech"]


@app.route("/")
def home():
    return render_template("index.html", company_types=COMPANY_TYPES)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read form inputs
        projects     = int(request.form["projects"])
        resume_score = float(request.form["resume_score"])
        skill_score  = float(request.form["skill_score"])
        company_type = request.form["company_type"]

        # Validate company_type
        if company_type not in COMPANY_TYPES:
            return render_template(
                "index.html",
                company_types=COMPANY_TYPES,
                error=f"Invalid company type: {company_type}"
            )

        # Build input DataFrame — must match training column names exactly
        input_df = pd.DataFrame([{
            "projects":     projects,
            "resume_score": resume_score,
            "skill_score":  skill_score,
            "company_type": company_type
        }])

        # Predict
        prediction = model.predict(input_df)[0]
        result = f"₹ {prediction:,.0f} per annum"

        return render_template(
            "index.html",
            company_types=COMPANY_TYPES,
            prediction=result,
            form_data=request.form
        )

    except ValueError as ve:
        return render_template(
            "index.html",
            company_types=COMPANY_TYPES,
            error=f"Invalid input: {ve}"
        )
    except Exception as e:
        return render_template(
            "index.html",
            company_types=COMPANY_TYPES,
            error=f"Prediction failed: {e}"
        )


# Optional: JSON API endpoint for programmatic access
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        input_df = pd.DataFrame([{
            "projects":     int(data["projects"]),
            "resume_score": float(data["resume_score"]),
            "skill_score":  float(data["skill_score"]),
            "company_type": data["company_type"]
        }])
        prediction = model.predict(input_df)[0]
        return jsonify({"predicted_salary": round(float(prediction), 2), "status": "success"})
    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400


if __name__ == "__main__":
    app.run(debug=True)
