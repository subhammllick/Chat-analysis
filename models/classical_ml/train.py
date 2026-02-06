# models/classical_ml/train.py
import pandas as pd
from xgboost import XGBClassifier
import pickle
import os
from sklearn.preprocessing import LabelEncoder

def train(df):
    TARGET_COL = "intent"   # We will predict intent

    # Drop raw text (XGBoost can't handle text directly)
    df = df.drop(columns=["text"])

    # Encode categorical columns
    encoders = {}
    for col in df.columns:
        if df[col].dtype == "object":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    model = XGBClassifier(n_estimators=100, max_depth=5, eval_metric="mlogloss")
    model.fit(X, y)

    os.makedirs("models/classical_ml", exist_ok=True)

    with open("models/classical_ml/model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/classical_ml/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)

    print("✅ Classical ML model trained to predict intent and saved!")
