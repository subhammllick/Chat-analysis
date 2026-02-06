from utils.data_loader import load_master

df = load_master()
df.to_parquet("data/processed/turn_level.parquet")
