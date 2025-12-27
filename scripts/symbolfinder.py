# scripts/symbolfinder.py

import ccxt

def main():
    try:
        exchange_id = input("🌐 Platform (e.g., binance, kucoin, okx): ").strip().lower()
        symbol_base = input("🔍 Symbol (e.g., SOL, BTC, ETH): ").strip().upper()

        if not exchange_id or not symbol_base:
            print("❌ Exchange dan symbol harus diisi.")
            return

        exchange_class = getattr(ccxt, exchange_id, None)
        if not exchange_class:
            print(f"❌ Exchange '{exchange_id}' tidak ditemukan di CCXT.")
            return

        exchange = exchange_class({'enableRateLimit': True})
        print(f"⏳ Loading markets from {exchange_id}...")
        exchange.load_markets()

        symbols = [
            s for s in exchange.symbols
            if s.startswith(f"{symbol_base}/") or s.startswith(f"{symbol_base}-")
        ]

        if not symbols:
            print(f"❌ Tidak ada market dengan symbol '{symbol_base}' di {exchange_id}.")
        else:
            print(f"\n✅ Terdapat {len(symbols)} market '{symbol_base}' di {exchange_id}:\n")
            for s in symbols:
                print(f"• {s}")

    except Exception as e:
        print(f"❌ Terjadi error: {e}")

if __name__ == "__main__":
    main()
