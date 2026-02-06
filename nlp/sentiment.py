from transformers import pipeline

sentiment_model = pipeline("sentiment-analysis")

def get_sentiment(text):
    return sentiment_model(text)[0]["label"]
