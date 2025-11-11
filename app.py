import gradio as gr
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import io
import matplotlib.pyplot as plt
from datetime import timedelta

# ---------------- Load artifacts ----------------
LSTM_PATH = "models/lstm_final.h5"
SCALER_PATH = "models/scaler.pkl"

try:
    model = tf.keras.models.load_model(LSTM_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
except Exception as e:
    print("⚠️ Warning:", e)
    model = None
    scaler = None

WINDOW_SIZE = 14

# ---------------- Helper functions ----------------
def prepare_series(df):
    """Ensure correct date/sales columns and sort."""
    df = df.copy()
    date_col = [c for c in df.columns if "date" in c.lower()][0]
    sales_col = [c for c in df.columns if "sale" in c.lower() or "demand" in c.lower()][0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    return df[[date_col, sales_col]].rename(columns={date_col:"date", sales_col:"sales"})

def forecast_future(model, last_window_scaled, n_days, scaler):
    preds_scaled = []
    window = last_window_scaled.copy()
    for _ in range(n_days):
        x = window.reshape((1, window.shape[0], 1))
        p = model.predict(x, verbose=0)[0, 0]
        preds_scaled.append(p)
        window = np.roll(window, -1)
        window[-1] = p
    preds_inv = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).ravel()
    return preds_inv

def make_plot(hist_df, future_dates, future_preds):
    plt.figure(figsize=(10,4))
    plt.plot(hist_df["date"], hist_df["sales"], label="Historical")
    plt.plot(future_dates, future_preds, label="Forecast", color="red")
    plt.title("Sales Forecast")
    plt.xlabel("Date"); plt.ylabel("Sales"); plt.legend()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close()
    return buf

# ---------------- Gradio logic ----------------
def predict_sales(file, forecast_days):
    if model is None or scaler is None:
        return "Model files not found. Upload trained model/scaler to ./models/", None

    try:
        df = pd.read_csv(file.name)
    except Exception as e:
        return f"Failed to read CSV: {e}", None

    df = prepare_series(df)
    scaled = scaler.transform(df[["sales"]])
    last_window = scaled[-WINDOW_SIZE:].reshape(-1)
    preds = forecast_future(model, last_window, forecast_days, scaler)

    last_date = df["date"].iloc[-1]
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days)
    img = make_plot(df, future_dates, preds)

    result = pd.DataFrame({"date": future_dates, "forecast_sales": preds})
    return result, img

# ---------------- UI ----------------
with gr.Blocks(title="Sales Forecasting LSTM App") as demo:
    gr.Markdown("## 📈 Sales Forecasting with LSTM Network")
    gr.Markdown("Upload a CSV file with columns like **Date** and **Sales**, and get a forecast for the next N days.")
    with gr.Row():
        file_input = gr.File(label="Upload sales CSV", file_types=[".csv"])
        days_input = gr.Slider(7, 60, value=30, step=1, label="Forecast Horizon (days)")
    forecast_btn = gr.Button("Generate Forecast")

    output_table = gr.Dataframe(label="Forecasted Sales")
    output_plot = gr.Image(label="Forecast Plot")

    forecast_btn.click(fn=predict_sales, inputs=[file_input, days_input],
                       outputs=[output_table, output_plot])

demo.launch()
