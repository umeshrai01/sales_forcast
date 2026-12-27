# Sales Forecasting App

Time series forecasting application built with TensorFlow and Gradio, hosted on Hugging Face Spaces at https://huggingface.co/spaces/umeshrai01/sales_forcast.

## Overview

`app.py` loads a trained Keras LSTM model (`models/lstm_final.h5`) and forecasts daily sales across a 7 to 60 day horizon using a 14 day sliding input window (`WINDOW_SIZE = 14`). Uploaded CSV files are parsed for a date column and a sales or demand column, and the interface outputs both a forecast table and a Matplotlib chart comparing historical and predicted values.

## Project Files

1. `app.py`: Data preprocessing, iterative multi step LSTM forecasting, Matplotlib chart generation, and Gradio UI.
2. `models/`: Saved Keras model checkpoints (`lstm_final.h5`, `lstm_best.h5`, `gru_final.h5`, `gru_best.h5`).
3. `requirements.txt`: Python dependencies (`gradio`, `tensorflow==2.12.0`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`).

## Running Locally

```bash
git clone https://github.com/umeshrai01/sales_forcast.git
cd sales_forcast
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Note: `app.py` also expects `models/scaler.pkl` alongside `models/lstm_final.h5` for inverse scaling. Ensure a matching `scaler.pkl` is placed in `models/` before running forecasts locally.
