import pandas as pd
import numpy as np
import ta


def load_data(path: str) -> pd.DataFrame:
    """
    Load OHLCV CSV into DataFrame. Expects 'datetime' column.
    Validates required columns: open, high, low, close, volume
    """
    df = pd.read_csv(path, parse_dates=['datetime'])
    df.set_index('datetime', inplace=True)
    df = df.astype(float)

    required_cols = {'open', 'high', 'low', 'close', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing columns: {required_cols - set(df.columns)}")

    return df


def add_indicators(df: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    """
    Add technical indicators & engineered features:
      - returns, log returns, lag features
      - volatility (ATR, Bollinger Bands)
      - trend (EMA, SMA, MACD)
      - momentum (RSI)
      - volume imbalance
      - price action patterns
      - time of day / session
    """
    df = df.copy()

    # Basic returns
    df['return'] = df['close'].pct_change()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1)).replace(-np.inf, 0).fillna(0)

    # Lag features
    for lag in [1, 2, 3]:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'return_lag_{lag}'] = df['return'].shift(lag)

    # Volatility
    atr = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=atr_window)
    df['atr'] = atr.average_true_range()

    # Trend indicators
    df['ema_10'] = ta.trend.EMAIndicator(df['close'], window=10).ema_indicator()
    df['ema_30'] = ta.trend.EMAIndicator(df['close'], window=30).ema_indicator()
    df['sma_20'] = ta.trend.SMAIndicator(df['close'], window=20).sma_indicator()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_middle'] = bb.bollinger_mavg()
    df['bb_lower'] = bb.bollinger_lband()

    # Momentum
    df['rsi_14'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    macd = ta.trend.MACD(df['close'])
    df['macd'] = macd.macd()
    df['macd_diff'] = macd.macd_diff()
    df['macd_cross'] = (df['macd_diff'] > 0).astype(int)

    # Volume
    df['vol_sma_20'] = df['volume'].rolling(20).mean()
    df['vol_imbalance'] = df['volume'] / df['vol_sma_20']

    # Rolling stats
    df['roll_std_10'] = df['close'].rolling(10).std()
    df['roll_max_10'] = df['close'].rolling(10).max()
    df['roll_min_10'] = df['close'].rolling(10).min()

    # Price Action: candle body, wick
    df['candle_body'] = abs(df['close'] - df['open'])
    df['candle_wick'] = (df['high'] - df['low']) - df['candle_body']
    df['bullish_engulf'] = ((df['close'] > df['open']) & (df['close'].shift(1) < df['open'].shift(1)) &
                            (df['close'] > df['open'].shift(1)) & (df['open'] < df['close'].shift(1))).astype(int)

    # Time-based features
    df['tod'] = df.index.hour + df.index.minute / 60.0
    df['hour_bin'] = pd.cut(df['tod'], bins=[0, 6, 12, 18, 24], labels=['night', 'morning', 'afternoon', 'evening'])

    df.dropna(inplace=True)
    return df


def add_target(df: pd.DataFrame, horizon: int = 15, target_pct: float = 0.012, mode: str = 'binary') -> pd.DataFrame:
    """
    Add prediction target:
    - binary: 1 if future return > target_pct
    - ternary: -1 if drop > -target_pct, 0 if in-between, 1 if rise
    - regression: raw future return
    """
    df = df.copy()
    future = df['close'].shift(-horizon)
    df['future_return'] = (future / df['close']) - 1

    if mode == 'binary':
        df['target'] = (df['future_return'] > target_pct).astype(int)
    elif mode == 'ternary':
        df['target'] = df['future_return'].apply(lambda x: 1 if x > target_pct else -1 if x < -target_pct else 0)
    elif mode == 'regression':
        df['target'] = df['future_return']
    else:
        raise ValueError("mode must be one of: 'binary', 'ternary', 'regression'")

    df.dropna(subset=['target'], inplace=True)
    return df


def build_features(df: pd.DataFrame, include_target: bool = False,
                   target_params: dict = None) -> pd.DataFrame:
    """
    Final preprocessing pipeline.
    include_target: if True, akan panggil add_target
    target_params: dict berisi parameter horizon, target_pct, mode
    """
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)

    df = add_indicators(df)

    if include_target:
        if target_params is None:
            target_params = dict(horizon=15, target_pct=0.012, mode='binary')
        df = add_target(df, **target_params)

    df.dropna(inplace=True)
    return df
