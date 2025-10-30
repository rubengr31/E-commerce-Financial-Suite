import pandas as pd

def aggregate_sales(transactions: pd.DataFrame, freq: str = 'M'):
    tx = transactions.copy()
    tx = tx.set_index('order_date')
    ts = tx['price'].resample(freq).sum().rename('sales').reset_index()
    return ts

def baseline_forecast(ts: pd.DataFrame, periods: int = 3):
    # naive forecast: use last period's value
    last = ts['sales'].iloc[-1]
    return [last for _ in range(periods)]
