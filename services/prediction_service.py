import joblib


def load_model(model_path):
    return joblib.load(model_path)


def predict(model, features):
    prediction = model.predict([features])
    return prediction[0]