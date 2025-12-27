# run_pipeline.py
import subprocess
import sys
import time
import os
import yaml
from datetime import datetime


def run_cmd(cmd):
    print(f"\n🚀 Running: {cmd}")
    start = time.time()
    result = subprocess.run(cmd, shell=True)
    end = time.time()
    if result.returncode != 0:
        print(f"❌ Error running command: {cmd}")
        sys.exit(1)
    print(f"✅ Done: {cmd} in {end - start:.2f} sec\n")


def main():
    print("🔥 Starting full ML trading pipeline with config...")

    # Load central config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    symbols = config['symbols']
    raw_data_dir = config['raw_data_dir']
    features_dir = config['features_dir']
    model_dir = config['model_dir']
    predictions_dir = config['predictions_dir']
    algo = config['algo']
    test_size = config['test_size']
    seed = config['seed']
    threshold = config['threshold']
    adx_window = config['adx_window']
    backtest_params = config['backtest']

    for symbol in symbols:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        raw_file = os.path.join(raw_data_dir, f"hyperliquid_{symbol}_1m.csv")
        features_file = os.path.join(features_dir, f"features_{symbol}_1m.csv")
        model_file = os.path.join(model_dir, f"model_{symbol}_{algo}.pkl")
        predictions_file = os.path.join(predictions_dir, f"predictions_{symbol}_1m.csv")

        # Step 1: Build features
        if os.path.exists(features_file):
            print(f"⚠️ {features_file} already exists. Skipping feature generation...")
        else:
            run_cmd(f"python scripts/build_features.py --raw {raw_file} --out {features_file}")

        # Step 2: Train model
        run_cmd(f"python scripts/train_model.py --features {features_file} --output {model_file} --algo {algo} --test-size {test_size} --seed {seed}")

        # Step 3: Predict
        run_cmd(f"python scripts/predictor.py --features {features_file} --model {model_file} --out {predictions_file} --threshold {threshold} --adx-window {adx_window}")

        # Step 4: Backtest
        run_cmd(
            f"python scripts/backtester.py --predictions {predictions_file} --price {raw_file} \
            --sl {backtest_params['sl']} --tp {backtest_params['tp']} \
            --risk {backtest_params['risk']} --init {backtest_params['init']}"
        )

    print("\n🎉 All done!")


if __name__ == '__main__':
    main()
