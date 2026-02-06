import joblib

model = joblib.load("models/classical_ml/model.pkl")

def score(features):
    return model.predict_proba([features])[0][1]
