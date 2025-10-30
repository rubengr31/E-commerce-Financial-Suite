import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

def train_cltv_model(df: pd.DataFrame, target_col: str = 'cltv_12m'):
    X = df.drop(['customer_id', target_col], axis=1)
    y = df[target_col]
    # simple train/test split (time-insensitive for demo)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    metrics = {'rmse': rmse}
    # save model
    joblib.dump(model, 'reports/cltv_model.joblib')
    return model, metrics
