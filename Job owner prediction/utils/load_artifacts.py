import pickle
import json
import os

def load_model_artifacts():
    with open("artifacts/model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("artifacts/label_encoder_y.pkl", "rb") as f:
        le_y = pickle.load(f)

    with open("artifacts/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    with open("artifacts/X_columns.json", "r") as f:
        X_columns = json.load(f)

    return model, le_y, encoders, X_columns
