import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

# =======================
# Konfigurasi Halaman
# =======================
st.set_page_config(page_title="Prediksi Penjualan SARIMA", layout="wide")
st.title("📊 Prediksi Penjualan dengan Metode SARIMA")

# =======================
# 1. Upload Data
# =======================
uploaded_file = st.file_uploader("Upload file penjualan (CSV/XLSX)", type=["csv", "xlsx"])
if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        data = pd.read_csv(uploaded_file, parse_dates=["Tanggal"])
    else:
        data = pd.read_excel(uploaded_file, parse_dates=["Tanggal"])

    data = data.sort_values("Tanggal").reset_index(drop=True)
    y = data.set_index("Tanggal")["Jumlah"]

    # =======================
    # Info Data
    # =======================
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📌 Informasi Data")
        st.write(f"Jumlah total data: **{len(y)}**")
        st.write("Periode data:")
        st.write(f"- Mulai: {y.index.min().date()}")
        st.write(f"- Akhir: {y.index.max().date()}")

    with col2:
        st.subheader("📈 Tren Data Penjualan")
        st.line_chart(y, use_container_width=True)

    # =======================
    # 2. Split Data (Training & Testing)
    # =======================
    train_data = y.iloc[:292]  # 1 Jan – 19 Okt 2023
    test_data = y.iloc[292:]   # 20 Okt – 31 Des 2023

    st.subheader("🔹 Pembagian Data")
    st.write(f"- Training: {len(train_data)} data (1 Jan – 19 Okt 2023)")
    st.write(f"- Testing: {len(test_data)} data (20 Okt – 31 Des 2023)")

    # =======================
    # 3. Fit Model SARIMA
    # =======================
    model = SARIMAX(
        train_data,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)

    st.subheader("📑 Parameter Model")
    st.write("SARIMA(1,0,1)(1,0,1,7)")

    # =======================
    # 4. Visualisasi Prediksi Data Testing
    # =======================
    y_forecast = results.get_prediction(start=test_data.index[0], end=test_data.index[-1], dynamic=False)
    y_forecast_ci = y_forecast.conf_int()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train_data.index, train_data, label="Training", color="blue")
    ax.plot(test_data.index, test_data, label="Aktual Testing", color="green")
    ax.plot(y_forecast.predicted_mean.index, y_forecast.predicted_mean, label="Prediksi Testing", color="red")
    ax.fill_between(
        y_forecast_ci.index,
        y_forecast_ci.iloc[:, 0],
        y_forecast_ci.iloc[:, 1],
        color="red", alpha=0.2
    )
    ax.set_title("Prediksi SARIMA pada Data Testing")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah Penjualan")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    # =======================
    # 5. Prediksi 1 Bulan ke Depan
    # =======================
    results_full = SARIMAX(
        y,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)

    forecast_steps = 31
    y_future = results_full.get_forecast(steps=forecast_steps)
    y_future_mean = y_future.predicted_mean
    y_future_ci = y_future.conf_int()

    st.subheader("📅 Prediksi 1 Bulan ke Depan (Setelah 31 Des 2023)")
    st.dataframe(
        pd.DataFrame({
            "Tanggal": y_future_mean.index,
            "Prediksi": y_future_mean.values,
            "Lower_CI": y_future_ci.iloc[:, 0].values,
            "Upper_CI": y_future_ci.iloc[:, 1].values
        }),
        use_container_width=True
    )

    # Visualisasi Prediksi Masa Depan
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(y.index, y, label="Data Aktual")
    ax.plot(y_future_mean.index, y_future_mean, label="Prediksi ke Depan", color="orange")
    ax.fill_between(
        y_future_ci.index,
        y_future_ci.iloc[:, 0],
        y_future_ci.iloc[:, 1],
        color="orange", alpha=0.2
    )
    ax.set_title("Prediksi 1 Bulan ke Depan (SARIMA)")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah Penjualan")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    # =======================
    # 6. Download Hasil Prediksi
    # =======================
    forecast_df = pd.DataFrame({
        "Tanggal": y_future_mean.index,
        "Prediksi": y_future_mean.values,
        "Lower_CI": y_future_ci.iloc[:, 0].values,
        "Upper_CI": y_future_ci.iloc[:, 1].values
    })
    csv = forecast_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Hasil Prediksi (CSV)",
        data=csv,
        file_name="prediksi_sarima.csv",
        mime="text/csv",
    )
