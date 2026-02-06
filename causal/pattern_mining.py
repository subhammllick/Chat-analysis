def detect_pattern(df):
    if (df["sentiment"] == "NEGATIVE").sum() > 3:
        return "repeated frustration"
    return "normal"
