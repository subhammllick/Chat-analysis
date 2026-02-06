from models.classical_ml.train import train
import pandas as pd

df = pd.read_parquet("data/processed/turn_level.parquet")
train(df)
