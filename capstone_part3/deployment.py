
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load trained model
model = joblib.load(
    BASE_DIR / "Random_Forest_Regressor.joblib"
)

# Load engineered features
data = pd.read_csv(
    BASE_DIR.parent / "capstone_part2" /
    "featured_traffic.csv",
    keep_default_na=False
)

features = list(model.feature_names_in_)

@app.route("/predict", methods=["GET"])
def predict():

    timestamp = request.args.get("datetime")

    selected = data[
        data["date_time"] == timestamp
    ]

    if selected.empty:

        logger.warning("Invalid timestamp supplied")

        return jsonify({
            "error": "Timestamp unavailable"
        }), 400

    prediction = model.predict(
        selected[features]
    ).mean()

    logger.info("Prediction generated successfully")

    return jsonify({
        "datetime": timestamp,
        "predicted_traffic": round(float(prediction), 2),
        "model": "Random Forest Regressor",
        "version": "Regression_v2"
    })

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(module)s - %(message)s",
        handlers=[
            logging.FileHandler(BASE_DIR / "deployment.log"),
            logging.StreamHandler()
        ]
    )

    logger.info("Deployment simulation started")

    app.run(port=5050, debug=False)
