# scripts/datafetcher.py
import ccxt
import pandas as pd
from datetime import datetime
import os

def parse_datetime_to_ms(dt_str):
    """Convert 'YYYY-MM-DD HH:MM' to milliseconds since epoch."""
    dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
    return int(dt.timestamp() * 1000)

def main():
    exch_name = input("🌐 Exchange (bybit, hyperliquid, kucoin): ").strip().lower()
    if exch_name == 'hyperliquid':
        print("ℹ️ Format simbol: BASE/USDC:USDC, contoh: SOL/USDC:USDC")
    symbol = input("📈 Symbol: ").upper()
    interval = input("⏱ Interval (1m,5m,15m,1h): ").strip()
    multi_since = input("📅 Start date(s)? Pisahkan dengan koma (YYYY-MM-DD HH:MM,...): ").strip()
    limit = int(input("🔢 Number of candles per date: "))

    if exch_name == 'hyperliquid':
        exchange = ccxt.hyperliquid({'enableRateLimit': True})

    elif exch_name == 'kucoin':
        exchange = ccxt.kucoin({'enableRateLimit' : True})

    else:
        exchange = ccxt.bybit({'enableRateLimit': True})

    exchange.load_markets()
    if symbol not in exchange.symbols:
        print(f"❌ Symbol '{symbol}' not found on {exchange.id}.")
        return

    os.makedirs("data", exist_ok=True)

    for dt_str in multi_since.split(","):
        dt_str = dt_str.strip()
        try:
            since_ms = parse_datetime_to_ms(dt_str)
            print(f"\n⏳ Fetching {limit}×{interval} candles for {symbol} since {dt_str}...")
            bars = exchange.fetch_ohlcv(symbol, timeframe=interval, since=since_ms, limit=limit)
        except Exception as e:
            print(f"⚠️ Gagal fetch tanggal {dt_str}: {e}")
            continue

        df = pd.DataFrame(bars, columns=['ts','open','high','low','close','volume'])
        df['datetime'] = pd.to_datetime(df['ts'], unit='ms').dt.strftime('%Y-%m-%d %H:%M')
        df = df[['datetime','open','high','low','close','volume']]

        for col in ['open','high','low','close','volume']:
            df[col] = df[col].map(lambda x: f"{x:.4f}")

        filetime = datetime.strptime(dt_str, "%Y-%m-%d %H:%M").strftime('%Y%m%d%H%M')
        filename = f"{exchange.id}_{symbol.replace('/','')}_{interval}_{filetime}.csv"
        filepath = os.path.join("data", filename)
        df.to_csv(filepath, index=False)

        print(f"✅ Saved to {filepath} | Rows: {len(df)} | From {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]}")

if __name__ == '__main__':
    main()
