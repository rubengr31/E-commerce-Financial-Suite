"""Feature engineering: RFM and aggregated customer features for CLTV."""
import pandas as pd
import numpy as np

def build_customer_features(transactions: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    # Merge price and cost
    tx = transactions.merge(products, on='product_id', how='left')
    tx['revenue'] = tx['quantity'] * tx['price']
    tx['profit'] = tx['quantity'] * (tx['price'] - tx['cost'])
    # reference date for recency (max date in data)
    ref_date = tx['order_date'].max() + pd.Timedelta(days=1)
    # RFM per customer
    rfm = tx.groupby('customer_id').agg({
        'order_date': lambda x: (ref_date - x.max()).days,
        'order_id': 'nunique',
        'revenue': 'sum'
    }).rename(columns={'order_date':'recency_days','order_id':'frequency','revenue':'monetary'})
    rfm.reset_index(inplace=True)
    # Additional features
    avg_order_value = tx.groupby('customer_id').apply(lambda g: g['revenue'].sum() / g['order_id'].nunique()).rename('avg_order_value')
    avg_items = tx.groupby('customer_id')['quantity'].mean().rename('avg_items_per_order')
    channels = tx.pivot_table(index='customer_id', columns='channel', values='order_id', aggfunc='nunique', fill_value=0)
    # assemble
    features = rfm.merge(avg_order_value, left_on='customer_id', right_index=True)
    features = features.merge(avg_items, left_on='customer_id', right_index=True)
    features = features.merge(channels.reset_index(), on='customer_id', how='left')
    # Fill missing channel columns
    features.fillna(0, inplace=True)
    # Target: simulated 12-month CLTV using monetary * retention proxy (here we use a simple heuristic)
    features['cltv_12m'] = features['monetary'] * (1 + features['frequency']*0.1)
    return features
