
import pickle
import statistics
import time
from pathlib import Path

import requests

# Load the same model used by the Flask API
with open(Path(__file__).parent / "lin_reg.bin", "rb") as f:
    dv, model = pickle.load(f)

# Use the same input records for all three methods
rides = [
    {
        "PULocationID": 10 + (i % 5),
        "DOLocationID": 50 + (i % 5),
        "trip_distance": 1.0 + (i % 10),
    }
    for i in range(1000)
]


def features(ride):
    return {
        "PU_DO": f"{ride['PULocationID']}_{ride['DOLocationID']}",
        "trip_distance": float(ride["trip_distance"]),
    }


# Warm up model and HTTP connection
model.predict(dv.transform([features(rides[0])]))

session = requests.Session()
url = "http://localhost:9696/predict"
session.post(url, json=rides[0], timeout=10).raise_for_status()


def measure_batch():
    start = time.perf_counter()
    X = dv.transform([features(ride) for ride in rides])
    predictions = model.predict(X)
    return time.perf_counter() - start, predictions


def measure_event_by_event():
    start = time.perf_counter()
    predictions = []

    for ride in rides:
        X = dv.transform([features(ride)])
        predictions.append(model.predict(X)[0])

    return time.perf_counter() - start, predictions


def measure_online():
    start = time.perf_counter()
    predictions = []
    latencies = []

    for ride in rides:
        request_start = time.perf_counter()
        response = session.post(url, json=ride, timeout=10)
        response.raise_for_status()
        latencies.append(
            (time.perf_counter() - request_start) * 1000
        )
        predictions.append(response.json()["duration"])

    return (
        time.perf_counter() - start,
        predictions,
        statistics.median(latencies),
    )


for name, benchmark in [
    ("Batch", measure_batch),
    ("Event-by-event", measure_event_by_event),
    ("Online HTTP", measure_online),
]:
    durations = []

    for _ in range(3):
        result = benchmark()
        durations.append(result[0])

    median_time = statistics.median(durations)
    throughput = len(rides) / median_time

    print(
        f"{name:15} "
        f"Time: {median_time:.3f}s | "
        f"Throughput: {throughput:.1f} predictions/s"
    )

    if name == "Online HTTP":
        print(f"Median request latency: {result[2]:.2f} ms")
