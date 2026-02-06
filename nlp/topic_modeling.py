def extract_topic(message):
    if "refund" in message:
        return "refund"
    return "general"
