import pickle
import time
import logging
from flask import Flask, request, jsonify, g
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "lin_reg.bin"
with open (MODEL_PATH, "rb") as f:
    dv, model = pickle.load(f)

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

@app.before_request
def start_timer():
    g.start_time = time.perf_counter()

@app.after_request
def log_request(response):
    elapsed_ms = (time.perf_counter() - g.start_time) * 1000
    app.logger.info(
        "path=%s status=%s latency_ms=%.2f",
        request.path,
        response.status_code,
        elapsed_ms
    )
    return response

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})

@app.route('/predict', methods=['POST'])
def predict():
    ride = request.get_json()

    features = {
        "PU_DO": f"{ride['PULocationID']}_{ride['DOLocationID']}",
        "trip_distance": float(ride["trip_distance"])
    }
    X = dv.transform([features])
    prediction = model.predict(X)[0]
    logging.info(f"Prediction: {prediction}")
    return jsonify({"duration": float(prediction)})
