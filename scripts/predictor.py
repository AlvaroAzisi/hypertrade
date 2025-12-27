#predictor.py
import pandas as pd
import joblib
import ta
import argparse
import os
import json


def predict(features: str, model_path: str, out_csv: str,
            threshold: float = 0.6, adx_window: int = 14) -> None:
    """
    Generate trade signals based on ML model predictions and ADX regime filter.
    Ensures feature alignment with the trained ML model.
    """
    # Load feature data
    print(f"📄 Loading features from: {features}")
    df = pd.read_csv(features)

    # Ensure datetime column parsed
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
    else:
        raise ValueError("Missing 'datetime' column in features CSV")

    # Load trained model
    print(f"🧠 Loading model from: {model_path}")
    model = joblib.load(model_path)

    # Prepare input for model: drop only datetime and target
    drop_cols = [c for c in ['datetime', 'target'] if c in df.columns]
    X = df.drop(columns=drop_cols)

    # Load expected features list from JSON
    feature_json_path = model_path.replace('.pkl', '_features.json')
    if not os.path.exists(feature_json_path):
        raise FileNotFoundError(f"❌ Feature list not found at {feature_json_path}")

    with open(feature_json_path, 'r') as f:
        feature_names = json.load(f)

    print(f"🔧 Aligning features: expected {len(feature_names)} columns")

    # Add missing columns
    for col in feature_names:
        if col not in X.columns:
            print(f"✨ Adding missing feature '{col}' with zeros")
            X[col] = 0.0

    # Drop extra columns
    extra = [c for c in X.columns if c not in feature_names]
    if extra:
        print(f"🚮 Dropping unexpected columns: {extra}")
        X = X.drop(columns=extra)

    # Reorder
    X = X[feature_names]

    # Encode categorical features like in training
    for col in X.select_dtypes(include=['object', 'category']).columns:
        print(f"🔠 Encoding categorical feature: {col}")
        X[col] = X[col].astype('category').cat.codes

    # Predict probabilities
    print("🔮 Generating prediction probabilities...")
    if hasattr(model, 'predict_proba'):
        df['pred_prob'] = model.predict_proba(X)[:, 1]
    else:
        df['pred_prob'] = model.decision_function(X)

    # ADX regime filter
    print(f"📈 Calculating ADX (window={adx_window})...")
    adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=adx_window)
    df['adx'] = adx.adx()

    # Generate binary signal
    print(f"⚙️ Applying threshold: prob >= {threshold} & ADX > 20...")
    df['signal'] = ((df['pred_prob'] >= threshold) & (df['adx'] > 20)).astype(int)

    # Prepare output dir
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    # Save output
    output_df = df[['datetime', 'pred_prob', 'adx', 'signal']]
    output_df.to_csv(out_csv, index=False)
    print(f"✅ Predictions saved to {out_csv}")

    print("📊 Features for prediction:", X.shape, "Columns:", list(X.columns))



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict signals using trained ML model')
    parser.add_argument('--features', required=True, help='Path to features CSV')
    parser.add_argument('--model', required=True, help='Path to trained model file')
    parser.add_argument('--out', required=True, help='Output CSV for predictions')
    parser.add_argument('--threshold', type=float, default=0.6, help='Probability threshold for buy signal')
    parser.add_argument('--adx-window', type=int, default=14, help='Window for ADX indicator')
    args = parser.parse_args()
    predict(args.features, args.model, args.out, args.threshold, args.adx_window)
