from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        attendance = float(request.form["attendance"])
        marks = float(request.form["marks"])
        family_income = float(request.form["family_income"])
        stress_level = float(request.form["stress_level"])
        backlogs = float(request.form["backlogs"])

        features = np.array([[attendance, marks, family_income, stress_level, backlogs]])
        prediction = model.predict(features)[0]

        if prediction == 1:
            risk = "HIGH Dropout Risk"
        else:
            risk = "LOW Dropout Risk"

        return render_template("result.html", result=risk)

    except Exception as e:
        return f"ERROR: {e}"

if __name__ == "__main__":
    app.run(debug=True)
