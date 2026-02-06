import pandas as pd
from utils.config import DATA_PATH

def load_master():
    return pd.read_csv(DATA_PATH)
