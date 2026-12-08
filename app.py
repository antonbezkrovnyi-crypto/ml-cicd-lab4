import os

import joblib
from flask import Flask, jsonify, request

N_FEATURES = 13
CLASSES = ["class_0", "class_1", "class_2"]

def create_app(model_path=None):
    app = Flask(__name__)
    path = model_path or os.environ.get("MODEL_PATH", "/app/model/model.joblib")
    model = joblib.load(path)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True) or {}
        features = body.get("features")
        if not isinstance(features, list) or len(features) != N_FEATURES:
            return jsonify(error=f"features must be a list of {N_FEATURES} numbers"), 400
        try:
            values = [float(x) for x in features]
        except (TypeError, ValueError):
            return jsonify(error="features must be numbers"), 400
        cls = int(model.predict([values])[0])
        return jsonify(prediction=cls, label=CLASSES[cls])

    return app

if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=8000)