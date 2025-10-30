# Lightweight Streamlit app to show CLTV predictions and sales forecast
import streamlit as st
import pandas as pd
import joblib
from src.data_loader import load_customers, load_transactions, load_products
from src.features import build_customer_features
from src.models.sales_forecast import aggregate_sales

st.title('E-commerce Financial Suite — Demo')
st.write('Simple demo showing CLTV predictions and sales aggregation.')

@st.cache_data
def load_data():
    tx = load_transactions('data/transactions.csv')
    customers = load_customers('data/customers.csv')
    products = load_products('data/products.csv')
    return tx, customers, products

tx, customers, products = load_data()
features = build_customer_features(tx, products)

st.subheader('Customer RFM sample')
st.dataframe(features.head())

st.subheader('CLTV predictions (saved model)')
try:
    model = joblib.load('reports/cltv_model.joblib')
    preds = model.predict(features.drop(['customer_id','cltv_12m'], axis=1))
    features['predicted_cltv'] = preds
    st.dataframe(features[['customer_id','cltv_12m','predicted_cltv']])
except Exception as e:
    st.info('Model not trained yet. Run `python main.py` to train and save a demo model.')

st.subheader('Sales')
ts = aggregate_sales(tx, freq='M')
st.line_chart(ts.set_index('order_date')['sales'])
