# scripts/build_features.py
import argparse
from pathlib import Path
from features import load_data, add_indicators, add_target
import os

def main(raw_path: str, output_path: str = None):
    print("📥 Loading raw OHLCV...")
    df = load_data(raw_path)

    print("🧮 Adding indicators...")
    df = add_indicators(df)

    print("🎯 Adding target...")
    df = add_target(df)

    # Generate default output path if not specified
    if not output_path:
        stem = Path(raw_path).stem
        symbol = stem.split('_')[1].split(':')[0]
        tf = stem.split('_')[-2]
        output_path = f"data/features_{symbol}_{tf}.csv"

    # Ensure datetime is a column for downstream
    df = df.reset_index()

    print(f"💾 Saving features to {output_path} ...")
    os.makedirs(Path(output_path).parent, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Done! Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build features from raw OHLCV data")
    parser.add_argument('--raw', required=True, help='Path to raw OHLCV CSV')
    parser.add_argument('--out', default=None, help='Output CSV for features')
    args = parser.parse_args()
    main(args.raw, args.out)
