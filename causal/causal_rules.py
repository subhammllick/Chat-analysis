def apply_rules(features):
    if features["neg_sentiment_count"] > 3:
        return 0.8
    return 0.2
