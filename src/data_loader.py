import pandas as pd
import os
from typing import Tuple

def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')
    return pd.read_csv(path)

def load_transactions(path: str) -> pd.DataFrame:
    df = _read_csv(path)
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['price'] = df['price'].astype(float)
    return df

def load_customers(path: str) -> pd.DataFrame:
    return _read_csv(path)

def load_products(path: str) -> pd.DataFrame:
    df = _read_csv(path)
    df['cost'] = df['cost'].astype(float)
    return df
