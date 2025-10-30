import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style='whitegrid')

def plot_rfm(df):
    fig, axes = plt.subplots(1,3, figsize=(15,4))
    sns.histplot(df['recency_days'], ax=axes[0])
    axes[0].set_title('Recency (days)')
    sns.histplot(df['frequency'], ax=axes[1])
    axes[1].set_title('Frequency (orders)')
    sns.histplot(df['monetary'], ax=axes[2])
    axes[2].set_title('Monetary (revenue)')
    plt.tight_layout()
    plt.show()

def plot_sales_ts(ts):
    plt.figure(figsize=(10,4))
    plt.plot(ts['order_date'], ts['sales'], marker='o')
    plt.title('Sales Time Series')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.show()
