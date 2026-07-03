import os
import joblib


def save_model(model):

    os.makedirs("model", exist_ok=True)

    model_path = "model/logistic_model.pkl"

    joblib.dump(model, model_path)

    print(f"\nModel Saved Successfully!")

    print(model_path)