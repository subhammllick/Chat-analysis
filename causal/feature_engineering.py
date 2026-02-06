def extract_features(df):
    return {
        "neg_sentiment_count": (df["sentiment"] == "NEGATIVE").sum(),
        "avg_delay": df["timestamp"].diff().mean()
    }
