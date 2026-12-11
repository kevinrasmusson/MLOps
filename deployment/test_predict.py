from predict import app

def test_prediction_api():
    client = app.test_client()

    response = client.post('/predict', json={
        "PULocationID": 10,
        "DOLocationID": 50,
        "trip_distance": 4.0
    })

    assert response.status_code == 200
    result = response.get_json()
    assert "duration" in result
    assert isinstance(result["duration"], float)

def test_health_api():
    client = app.test_client()

    response = client.get('/health')

    assert response.status_code == 200
    result = response.get_json()
    assert result == {"status": "healthy"}