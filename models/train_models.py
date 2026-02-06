import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except:
    HAS_XGB = False

os.makedirs("models", exist_ok=True)

df = pd.read_parquet("data/processed/turn_level.parquet")

# Normalize schema
if "conversation_id" not in df.columns and "transcript_id" in df.columns:
    df = df.rename(columns={"transcript_id": "conversation_id"})

# -----------------------------
# Feature engineering (robust)
# -----------------------------
features = df.groupby("conversation_id").agg(
    num_turns=("turn_id", "count"),
    unique_intents=("intent", "nunique"),
).reset_index()

# Optional features if available
if "neg_sentiment" in df.columns:
    neg_feat = df.groupby("conversation_id")["neg_sentiment"].mean().reset_index(name="neg_sentiment_mean")
    features = features.merge(neg_feat, on="conversation_id", how="left")
else:
    features["neg_sentiment_mean"] = 0.0  # fallback

# Labels (conversation-level escalation)
if "escalated" in df.columns:
    labels = df.groupby("conversation_id")["escalated"].max().values
else:
    # ⚠️ Demo fallback only (replace with real labels if you have them)
    labels = np.random.choice([0, 1], size=len(features))

X = features[["num_turns", "unique_intents", "neg_sentiment_mean"]]
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

if HAS_XGB:
    models["XGBoost"] = XGBClassifier(eval_metric="logloss")

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5
    })

    joblib.dump(model, f"models/{name.replace(' ', '_').lower()}.joblib")

metrics_df = pd.DataFrame(results)
metrics_df.to_csv("models/model_metrics.csv", index=False)

print("✅ Models trained successfully")
print(metrics_df)
