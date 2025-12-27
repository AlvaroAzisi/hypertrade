import pandas as pd

pred = pd.read_csv("signals/sol_usdc_signals.csv", parse_dates=['datetime'])
price = pd.read_csv("data/merged/merged_kucoin_SOLUSDT_5m.csv", parse_dates=['datetime'])

start = max(pred['datetime'].min(), price['datetime'].min())
end = min(pred['datetime'].max(), price['datetime'].max())
print(f"Common range: {start} → {end}")

# Cek join
merged = pred.set_index('datetime').join(price.set_index('datetime')[['close']], how='inner')
print(f"Merged rows: {len(merged)} | Predictions: {len(pred)} | Prices: {len(price)}")
