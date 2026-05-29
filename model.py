import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings("ignore")

# ── 데이터 다운로드 ───────────────────────────────────
def load_stock_data(ticker="AAPL", period="2y"):
    print(f"{ticker} 데이터 다운로드 중...")
    df = yf.download(ticker, period=period, auto_adjust=True)
    df = df[["Close"]].dropna()
    print(f"데이터 shape: {df.shape}")
    return df

# ── 데이터 전처리 ─────────────────────────────────────
def preprocess_data(df, seq_length=60):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[["Close"]])

    X, y = [], []
    for i in range(seq_length, len(scaled)):
        X.append(scaled[i-seq_length:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    return X_train, X_test, y_train, y_test, scaler, split

# ── LSTM 모델 ─────────────────────────────────────────
def build_model(seq_length=60):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(seq_length, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model

# ── 학습 ─────────────────────────────────────────────
def train_model(model, X_train, y_train):
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )
    return history

# ── 예측 ─────────────────────────────────────────────
def predict(model, X_test, scaler):
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)
    return predictions