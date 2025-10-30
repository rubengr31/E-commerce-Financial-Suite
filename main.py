from src.data_loader import load_transactions, load_customers, load_products
from src.features import build_customer_features
from src.models.cltv_model import train_cltv_model
from src.models.sales_forecast import aggregate_sales, baseline_forecast

def main():
    transactions = load_transactions('data/transactions.csv')
    customers = load_customers('data/customers.csv')
    products = load_products('data/products.csv')
    print(f'Loaded {len(transactions)} transactions, {len(customers)} customers')

    features = build_customer_features(transactions, products)
    print('Customer features sample:')
    print(features.head())

    model, metrics = train_cltv_model(features)
    print('CLTV model metrics:', metrics)

    sales_ts = aggregate_sales(transactions)
    forecast = baseline_forecast(sales_ts, periods=3)
    print('Sales forecast (next periods):')
    print(forecast)

if __name__ == '__main__':
    main()
