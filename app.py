
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Analisis Supermarket Sales",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Analisis Penjualan Supermarket")
st.write("Dashboard analisis data dan prediksi penjualan supermarket.")

file = st.file_uploader(
    "Upload dataset Supermarket Sales (CSV)",
    type=["csv"]
)

if file is not None:
    df = pd.read_csv(file)

    st.subheader("1. Data Transaksi")
    st.dataframe(df.head(10), use_container_width=True)

    if "Sales" not in df.columns:
        st.error("Kolom Sales tidak ditemukan dalam dataset.")
        st.stop()

    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    data = df.dropna(subset=["Sales"]).copy()

    st.subheader("2. Ringkasan Penjualan")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Penjualan", f"{data['Sales'].sum():,.2f}")
    col2.metric("Jumlah Transaksi", f"{len(data):,}")
    col3.metric("Rata-rata Penjualan", f"{data['Sales'].mean():,.2f}")

    st.subheader("3. Penjualan Berdasarkan Kategori Produk")

    if "Product line" in data.columns:
        produk = data.groupby("Product line")["Sales"].sum()

        fig, ax = plt.subplots(figsize=(10, 5))
        produk.plot(kind="bar", ax=ax)
        ax.set_xlabel("Kategori Produk")
        ax.set_ylabel("Total Penjualan")
        ax.set_title("Penjualan Setiap Kategori Produk")
        plt.xticks(rotation=35)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("4. Penjualan Berdasarkan Cabang")

    if "Branch" in data.columns:
        cabang = data.groupby("Branch")["Sales"].sum()

        fig, ax = plt.subplots(figsize=(7, 4))
        cabang.plot(kind="bar", ax=ax)
        ax.set_xlabel("Cabang")
        ax.set_ylabel("Total Penjualan")
        ax.set_title("Penjualan Setiap Cabang")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("5. Metode Pembayaran")

    if "Payment" in data.columns:
        pembayaran = data["Payment"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 5))
        pembayaran.plot(kind="pie", autopct="%1.1f%%", ax=ax)
        ax.set_ylabel("")
        ax.set_title("Persentase Metode Pembayaran")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("6. Prediksi Penjualan dengan Linear Regression")

    fitur = [
        "Unit price",
        "Quantity",
        "Branch",
        "Product line",
        "Customer type"
    ]

    if all(kolom in data.columns for kolom in fitur):
        model_data = data[fitur + ["Sales"]].dropna().copy()

        X = model_data[fitur]
        y = model_data["Sales"]

        if len(model_data) < 5:
            st.warning("Data terlalu sedikit untuk melakukan pemodelan.")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            numerik = ["Unit price", "Quantity"]
            kategorikal = ["Branch", "Product line", "Customer type"]

            preprocessing = ColumnTransformer(
                transformers=[
                    ("kategori", OneHotEncoder(handle_unknown="ignore"),
                     kategorikal)
                ],
                remainder="passthrough"
            )

            model = Pipeline([
                ("preprocessing", preprocessing),
                ("regresi", LinearRegression())
            ])

            model.fit(X_train, y_train)
            prediksi = model.predict(X_test)

            mae = mean_absolute_error(y_test, prediksi)
            rmse = np.sqrt(mean_squared_error(y_test, prediksi))
            r2 = r2_score(y_test, prediksi)

            st.write("Hasil Evaluasi Model")

            a, b, c = st.columns(3)
            a.metric("MAE", f"{mae:.4f}")
            b.metric("RMSE", f"{rmse:.4f}")
            c.metric("R2 Score", f"{r2:.4f}")

            hasil = pd.DataFrame({
                "Sales Aktual": y_test.values,
                "Sales Prediksi": prediksi
            })

            st.write("Perbandingan Aktual dan Prediksi")
            st.dataframe(hasil.head(10), use_container_width=True)

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(y_test, prediksi)
            ax.set_xlabel("Sales Aktual")
            ax.set_ylabel("Sales Prediksi")
            ax.set_title("Aktual vs Prediksi")
            st.pyplot(fig)
            plt.close(fig)

    else:
        st.warning("Beberapa kolom fitur untuk prediksi tidak ditemukan.")

    st.success("Analisis Supermarket Sales berhasil ditampilkan!")

else:
    st.info("Silakan upload file CSV Supermarket Sales untuk memulai analisis.")
