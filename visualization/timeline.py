def build_timeline(df):
    return list(zip(df.turn_id, df.message))
