# backtester.py (full updated with trade log saving)

import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
from datetime import datetime

def backtest(pred_csv: str, price_csv: str,
             sl: float = 0.005, tp: float = 0.015,
             risk: float = 0.01, init_balance: float = 1000,
             log_path: str = None) -> None:
    # Load predictions and price data
    df_pred = pd.read_csv(pred_csv, parse_dates=['datetime']).set_index('datetime')
    df_price = pd.read_csv(price_csv, parse_dates=['datetime']).set_index('datetime')
    df = df_pred.join(df_price['close'], how='inner')

    balance = init_balance
    position = 0.0
    equity_curve = []
    trades = []
    trade_logs = []

    entry_price = None
    entry_time = None

    for timestamp, row in df.iterrows():
        price = row['close']
        signal = row['signal']

        # 🚀 Entry
        if signal == 1 and position == 0:
            position = (balance * risk) / (sl * price)
            entry_price = price
            entry_time = timestamp
            print(f"🔔 Open @ {timestamp} | Price: {price:.4f} | Position size: {position:.2f}")

        # 🚩 Exit
        elif position > 0:
            change = (price - entry_price) / entry_price
            if change >= tp or change <= -sl:
                exit_time = timestamp
                pnl = position * (price - entry_price)
                balance += pnl
                trades.append(pnl)
                result = "TP" if change >= tp else "SL"
                print(f"{'✅' if result == 'TP' else '❌'} {result} hit @ {exit_time} | Exit {price:.4f} | PnL: {pnl:.2f}")
                trade_logs.append({
                    "datetime_open": entry_time,
                    "price_open": entry_price,
                    "datetime_close": exit_time,
                    "price_close": price,
                    "position_size": position,
                    "sl": sl,
                    "tp": tp,
                    "pnl": pnl,
                    "result": result
                })
                position = 0.0
                entry_price = None
                entry_time = None

        equity = balance + (position * price if position > 0 else 0)
        equity_curve.append(equity)

    # Save trade logs to CSV if path provided
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        pd.DataFrame(trade_logs).to_csv(log_path, index=False)
        print(f"📝 Trade log saved to {log_path}")

    # Summary metrics
    total_trades = len(trades)
    wins = sum(1 for t in trades if t > 0)
    losses = total_trades - wins
    win_rate = wins / total_trades if total_trades > 0 else 0
    total_return = equity_curve[-1] - init_balance
    avg_pnl = sum(trades) / total_trades if total_trades > 0 else 0

    print("\n🧮 Backtest Summary 🧮")
    print(f"🔢 Total trades : {total_trades}")
    print(f"✅ Wins        : {wins}")
    print(f"❌ Losses      : {losses}")
    print(f"📈 Win rate    : {win_rate:.2%}")
    print(f"💰 Return      : {total_return:.2f}")
    print(f"🎯 Avg P/L     : {avg_pnl:.2f}\n")

    # Plot equity curve
    plt.figure(figsize=(10, 5))
    plt.plot(equity_curve, label='Equity Curve', linewidth=2)
    plt.title('💹 Backtest Equity Curve')
    plt.xlabel('Step')
    plt.ylabel('Balance')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # Save plot file
    os.makedirs("results", exist_ok=True)
    plot_path = "results/equity_curve.png"
    plt.savefig(plot_path)
    print(f"📊 Equity curve plot saved to {plot_path}")

    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='🎲 Backtest ML signals with style!')
    parser.add_argument('--predictions', required=True, help='CSV of predicted signals')
    parser.add_argument('--price', required=True, help='CSV of OHLCV price data')
    parser.add_argument('--sl', type=float, default=0.005, help='Stop-loss percentage')
    parser.add_argument('--tp', type=float, default=0.015, help='Take-profit percentage')
    parser.add_argument('--risk', type=float, default=0.01, help='Risk fraction per trade')
    parser.add_argument('--init', type=float, default=1000, help='Initial balance')
    parser.add_argument('--log-path', default=None, help='Optional CSV path to save full trade logs')
    args = parser.parse_args()
    backtest(args.predictions, args.price, args.sl, args.tp, args.risk, args.init, args.log_path)
