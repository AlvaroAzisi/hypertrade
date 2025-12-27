import time
import pandas as pd
import joblib
import ccxt
import json
import os
from datetime import datetime, UTC
from scripts.features import build_features  # Pastikan ini sesuai modul kamu

# --- CONFIG ---
SYMBOL = 'SOL/USDC:USDC'
INTERVAL = '1m'
SL_PCT = 0.005
TP_PCT = 0.015
RISK = 0.01
MODEL_PATH = 'models/sol_model.pkl'
LOG_FILE = 'paperlog.csv'
CANDLE_LIMIT = 50
SLEEP_INTERVAL = 60  # seconds
EXCHANGE = ccxt.hyperliquid({'enableRateLimit': True})
EXCHANGE.load_markets()


def fetch_live_candles():
    bars = EXCHANGE.fetch_ohlcv(SYMBOL, timeframe=INTERVAL, limit=CANDLE_LIMIT)
    df = pd.DataFrame(bars, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['ts'], unit='ms')
    return df


def simulate_trade(entry_price, current_price):
    change = (current_price - entry_price) / entry_price
    if change >= TP_PCT:
        return 'TP', change * 100
    elif change <= -SL_PCT:
        return 'SL', change * 100
    return 'OPEN', change * 100


def main():
    print("🚀 Starting Paper Trader...")

    # Load model
    model = joblib.load(MODEL_PATH)

    # Load expected feature names
    feature_path = MODEL_PATH.replace('.pkl', '_features.json')
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"⚠️ Feature definition file not found: {feature_path}")

    with open(feature_path, 'r') as f:
        expected_features = json.load(f)

    # Initialize log file if not exists
    if not os.path.exists(LOG_FILE):
        pd.DataFrame(columns=['time', 'price', 'signal', 'status', 'pnl_pct']).to_csv(LOG_FILE, index=False)

    in_position = False
    entry_price = 0.0
    entry_time = None

    while True:
        try:
            df = fetch_live_candles()
            latest_price = float(df['close'].iloc[-1])
            features = build_features(df.copy())

            # Drop unwanted columns (like 'ts') if present
            drop_cols = set(features.columns) - set(expected_features)
            if drop_cols:
                features = features.drop(columns=list(drop_cols))

            # Validate feature set
            missing = set(expected_features) - set(features.columns)
            extra = set(features.columns) - set(expected_features)

            if missing or extra:
                print(f"⚠️ Feature mismatch:")
                if missing:
                    print(f"   Missing: {missing}")
                if extra:
                    print(f"   Extra:   {extra}")
                raise ValueError("Live features do not match training features.")

            # Ensure column order matches training
            X_live = features[expected_features].iloc[[-1]]
            signal = model.predict(X_live)[0]

            #now = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
            now = datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')

            if not in_position and signal == 1:
                print(f"🔔 Buy @ {now} | Price: {latest_price:.4f}")
                in_position = True
                entry_price = latest_price
                entry_time = now
            elif in_position:
                status, pnl = simulate_trade(entry_price, latest_price)
                if status != 'OPEN':
                    print(f"🏁 {status} @ {now} | Exit {latest_price:.4f} | PnL: {pnl:.2f}%")
                    pd.DataFrame([{
                        'time': entry_time,
                        'price': entry_price,
                        'signal': 'buy',
                        'status': status,
                        'pnl_pct': pnl
                    }]).to_csv(LOG_FILE, mode='a', header=False, index=False)
                    in_position = False
                    entry_price = 0.0
            else:
                print(f"💤 Waiting @ {now} | Price: {latest_price:.4f}")

        except Exception as e:
            print(f"⚠️ Error: {e}")

        time.sleep(SLEEP_INTERVAL)


if __name__ == '__main__':
    main()
