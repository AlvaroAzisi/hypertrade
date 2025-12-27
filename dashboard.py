import streamlit as st
import pandas as pd
import os
import glob

st.set_page_config(layout="wide", page_title="📊 ML Trading Dashboard")

st.title("🚀 Real-time ML Trading Monitor")

pred_dir = "data"
pred_files = sorted(glob.glob(os.path.join(pred_dir, "predictions_*.csv")), reverse=True)

selected_file = st.selectbox("📂 Pilih pair:", pred_files)

if selected_file:
    df = pd.read_csv(selected_file)
    st.subheader("📈 Latest Predictions")
    st.write(df.tail(20))

    st.line_chart(df.set_index("datetime")[["pred_prob"]].tail(100))
    st.line_chart(df.set_index("datetime")[["adx"]].tail(100))

    st.bar_chart(df.set_index("datetime")[["signal"]].tail(100))

    st.success(f"✅ Loaded: {os.path.basename(selected_file)}")
