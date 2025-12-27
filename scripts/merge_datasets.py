import os
import pandas as pd
import glob

def main():
    data_dir = "data"
    print("📁 Available files:")
    for file in sorted(os.listdir(data_dir)):
        print("   -", file)

    exchange = input("🌐 Exchange (e.g., okx): ").lower()
    symbol = input("📈 Symbol (e.g., SOLUSDT): ").upper()
    interval = input("⏱ Interval (e.g., 5m): ").lower()

    pattern = f"{data_dir}/{exchange}_{symbol}_{interval}_*.csv"
    files = sorted(glob.glob(pattern))

    if not files:
        print("❌ No matching files found.")
        return

    print(f"\n🔍 Found {len(files)} matching file(s):")
    for f in files:
        print("   -", os.path.basename(f))

    confirm = input("✅ Merge these files? (y/n): ").lower()
    if confirm != "y":
        print("🚫 Merge cancelled.")
        return

    dfs = []
    for file in files:
        try:
            df = pd.read_csv(file)
            dfs.append(df)
        except Exception as e:
            print(f"⚠️ Error reading {file}: {e}")

    if not dfs:
        print("❌ No dataframes loaded. Exiting.")
        return

    df_merged = pd.concat(dfs, ignore_index=True)

    if 'timestamp' in df_merged.columns:
        df_merged.drop_duplicates(subset='timestamp', inplace=True)
        df_merged.sort_values(by='timestamp', inplace=True)

    output_path = f"{data_dir}/merged_{exchange}_{symbol}_{interval}.csv"
    df_merged.to_csv(output_path, index=False)
    print(f"\n✅ Merged dataset saved to: {output_path}")
    print(f"🧮 Total rows: {len(df_merged)}")

if __name__ == "__main__":
    main()
