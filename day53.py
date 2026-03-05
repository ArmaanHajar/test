import yfinance as yf
import pandas as pd
from scipy.stats import ttest_1samp

# Download historical price data
oil_df = yf.download('CL=F', start='2015-01-01')
vix_df = yf.download('^VIX', start='2015-01-01')

# Combine into one DataFrame
df = pd.concat([oil_df['Close'], vix_df['Close']], axis=1)
df.columns = ['oil', 'vix']
df.dropna(inplace=True)

# Calculate returns and z-score
df['oil_return'] = df['oil'].pct_change()
df['vix_return'] = df['vix'].pct_change()
df['zscore'] = (df['oil_return'] - df['oil_return'].rolling(30).mean()) / df['oil_return'].rolling(30).std()
df['is_spike'] = df['zscore'] > 2

# Create lagged VIX return (lag 53)
df['vix_lag_53'] = df['vix_return'].shift(-53)

# Subset to spike days and drop NaNs
spike_53 = df[df['is_spike']]['vix_lag_53'].dropna()

# Perform one-sample t-test
t_stat, p_val = ttest_1samp(spike_53, 0)

# Print results
print(f"Number of spike events: {len(spike_53)}")
print(f"Mean VIX return at lag 53: {spike_53.mean():.4f}")
print(f"Standard deviation: {spike_53.std():.4f}")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_val:.4f}")
