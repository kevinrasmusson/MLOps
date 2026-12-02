import pickle
from flask import Flask, request, jsonify

with open ("lin_reg.bin", "rb") as f:
    dv, model = pickle.load(f)

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    ride = request.get_json()

    features = {
        "PU_DO": f"{ride['PULocationID']}_{ride['DOLocationID']}",
        "trip_distance": float(ride["trip_distance"])
    }
    X = dv.transform([features])
    prediction = model.predict(X)[0]
    return jsonify({"duration": float(prediction)})
