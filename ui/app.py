# ---- A small web UI for the house price model ----
# The dataset describes an AREA (a census block), not one house. The form asks
# simple per-home questions, turns them into the area totals the model was
# trained on, adds the same features as training (src/features.py), and sends
# them to the model's /invocations.
import os
 
import pandas as pd
import requests
from flask import Flask, render_template, request
 
from src.features import add_features
 
# Where the model runs: Docker (Module 06) or KServe (Module 07)
MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:5002/invocations")
 
# (form field, question, hint, start value): close to the request.json district
QUESTIONS = [
    ("rooms", "Rooms per home", "all rooms: bedrooms, living, kitchen…", 7),
    ("bedrooms", "Bedrooms per home", "", 2),
    ("homes", "Homes in the area", "a census block has about 100–1,000 homes", 126),
    ("people", "People per home", "", 2.6),
    ("income", "Median household income ($ per year)", "1990 dollars", 83252),
    ("age", "Typical age of the homes (years)", "", 41),
    ("latitude", "Latitude", "San Francisco 37.77, Los Angeles 34.05", 37.88),
    ("longitude", "Longitude", "San Francisco -122.42, Los Angeles -118.24", -122.23),
]
OCEAN_CHOICES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
 
app = Flask(__name__)
 
 
def to_model_row(v):
    """Per-home answers -> the area totals the model was trained on."""
    return {
        "longitude": v["longitude"],
        "latitude": v["latitude"],
        "housing_median_age": v["age"],
        "total_rooms": v["rooms"] * v["homes"],
        "total_bedrooms": v["bedrooms"] * v["homes"],
        "population": v["people"] * v["homes"],
        "households": v["homes"],
        "median_income": v["income"] / 10000,   # the dataset counts income in $10,000s
        "ocean_proximity": v["ocean"],
    }
 
 
@app.route("/", methods=["GET", "POST"])
def index():
    values = {name: start for name, _, _, start in QUESTIONS}
    values["ocean"] = "NEAR BAY"
    price, sent, error = None, None, None
    if request.method == "POST":
        values = {name: float(request.form[name]) for name, _, _, _ in QUESTIONS}
        values["ocean"] = request.form["ocean"]
        sent = to_model_row(values)
        # Same feature engineering as training: 3 new columns + 5 one-hot columns
        row = add_features(pd.DataFrame([sent]))
        payload = {"dataframe_split": row.to_dict(orient="split", index=False)}
        try:
            reply = requests.post(MODEL_URL, json=payload, timeout=10)
            reply.raise_for_status()
            price = reply.json()["predictions"][0]
        except Exception as e:
            error = f"Could not reach the model at {MODEL_URL}: {e}"
    return render_template("index.html", questions=QUESTIONS, values=values,
                           choices=OCEAN_CHOICES, price=price, sent=sent,
                           error=error, model_url=MODEL_URL)
 
 
@app.route("/healthz")
def healthz():
    return "ok"
 
 
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
