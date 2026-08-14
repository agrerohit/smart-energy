from flask import Flask, render_template, request

import pandas as pd
import joblib
import sqlite3
import os
from datetime import datetime

app = Flask(__name__)

# Database path
if os.environ.get("VERCEL"):
    DB_PATH = "/tmp/smartenergy.db"
else:
    DB_PATH = "smartenergy.db"

# Load trained ML model
model = joblib.load("model/energy_model.pkl")
features = joblib.load("model/features.pkl")


# Create database
def create_database():
    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            lights REAL,
            temperature REAL,
            humidity REAL,
            outdoor_temperature REAL,
            outdoor_humidity REAL,
            windspeed REAL,
            prediction REAL,
            bill REAL
        )
    """)

    conn.commit()
    conn.close()


create_database()


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction page
@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":
        return render_template("predict.html")

    # Get values from website
    lights = float(request.form["lights"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])
    outdoor_temperature = float(request.form["outdoor_temperature"])
    outdoor_humidity = float(request.form["outdoor_humidity"])
    windspeed = float(request.form["windspeed"])

    # Prepare input for ML model
    input_data = pd.DataFrame([[
        lights,
        temperature,
        humidity,
        outdoor_temperature,
        outdoor_humidity,
        windspeed
    ]], columns=features)

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Simple estimated cost
    estimated_bill = (prediction / 1000) * 8

    # Determine status
    if prediction < 100:
        status = "Low Consumption"
    elif prediction < 300:
        status = "Normal Consumption"
    else:
        status = "High Consumption"

    # Save prediction in database
    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        INSERT INTO predictions
        (
            date,
            lights,
            temperature,
            humidity,
            outdoor_temperature,
            outdoor_humidity,
            windspeed,
            prediction,
            bill
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        lights,
        temperature,
        humidity,
        outdoor_temperature,
        outdoor_humidity,
        windspeed,
        float(prediction),
        float(estimated_bill)
    ))

    conn.commit()
    conn.close()

    return render_template(
        "predict.html",
        prediction=round(prediction, 2),
        bill=round(estimated_bill, 2),
        status=status
    )


# Prediction history
@app.route("/history")
def history():
    conn = sqlite3.connect(DB_PATH) 

    predictions = conn.execute("""
        SELECT *
        FROM predictions
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    return render_template(
        "history.html",
        predictions=predictions
    )

@app.route("/dashboard")
def dashboard():

    conn = sqlite3.connect(DB_PATH)

    # Total predictions
    total_predictions = conn.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]

    # Average consumption
    avg_consumption = conn.execute(
        "SELECT AVG(prediction) FROM predictions"
    ).fetchone()[0]

    # Average estimated cost
    avg_cost = conn.execute(
        "SELECT AVG(bill) FROM predictions"
    ).fetchone()[0]

    # Highest consumption
    max_consumption = conn.execute(
        "SELECT MAX(prediction) FROM predictions"
    ).fetchone()[0]

    # Recent predictions for chart
    recent_predictions = conn.execute("""
        SELECT date, prediction
        FROM predictions
        ORDER BY id DESC
        LIMIT 10
    """).fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        avg_consumption=round(avg_consumption or 0, 2),
        avg_cost=round(avg_cost or 0, 2),
        max_consumption=round(max_consumption or 0, 2),
        recent_predictions=recent_predictions
    )
if __name__ == "__main__":
    app.run(debug=True)