import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import yfinance as yf
from model import load_stock_data, preprocess_data, build_model, train_model, predict

# ── 페이지 설정 ──────────────────────────────────────
st.set_page_config(
    page_title="📈 Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

# ── CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: white;
        border-radius: 15px;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ── 헤더 ────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📈 Stock Price Prediction</h1>
    <p>LSTM 딥러닝 기반 주식 가격 예측 시스템</p>
    <p>TensorFlow | Keras | Yahoo Finance 실제 데이터</p>
</div>
""", unsafe_allow_html=True)

# ── 사이드바 ─────────────────────────────────────────
st.sidebar.title("⚙️ 설정")
ticker = st.sidebar.selectbox("주식 선택", [
    "AAPL (Apple)", "GOOGL (Google)", "MSFT (Microsoft)",
    "TSLA (Tesla)", "AMZN (Amazon)", "NVDA (NVIDIA)",
    "META (Meta)", "005930.KS (삼성전자)"
])
ticker_code = ticker.split(" ")[0]
period = st.sidebar.selectbox("기간", ["1y", "2y", "3y"], index=1)
seq_length = st.sidebar.slider("시퀀스 길이", 30, 90, 60)

# ── 데이터 로드 ──────────────────────────────────────
st.subheader("📊 주가 데이터")

with st.spinner(f"{ticker_code} 데이터 불러오는 중..."):
    df = load_stock_data(ticker_code, period)

# Close 컬럼 정리
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[["Close"]].copy()
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
df = df.dropna()

col1, col2, col3, col4 = st.columns(4)
col1.metric("종목", ticker_code)
col2.metric("현재가", f"${df['Close'].iloc[-1]:.2f}")
col3.metric("최고가", f"${df['Close'].max():.2f}")
col4.metric("최저가", f"${df['Close'].min():.2f}")

# 주가 차트
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df.index, y=df["Close"],
    mode="lines", name="종가",
    line=dict(color="#667eea", width=2)
))
fig.update_layout(
    title=f"{ticker_code} 주가 추이",
    xaxis_title="날짜",
    yaxis_title="가격 ($)",
    plot_bgcolor="white",
    paper_bgcolor="white",
)
st.plotly_chart(fig, use_container_width=True)

# ── 이동평균 ─────────────────────────────────────────
st.markdown("---")
st.subheader("📉 이동평균 분석")

df["MA20"] = df["Close"].rolling(20).mean()
df["MA50"] = df["Close"].rolling(50).mean()
df["MA200"] = df["Close"].rolling(200).mean()

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df.index, y=df["Close"], name="종가", line=dict(color="#667eea", width=1)))
fig2.add_trace(go.Scatter(x=df.index, y=df["MA20"], name="MA20", line=dict(color="#ff6b6b", width=2)))
fig2.add_trace(go.Scatter(x=df.index, y=df["MA50"], name="MA50", line=dict(color="#ffd93d", width=2)))
fig2.add_trace(go.Scatter(x=df.index, y=df["MA200"], name="MA200", line=dict(color="#6bcb77", width=2)))
fig2.update_layout(
    title="이동평균선",
    plot_bgcolor="white",
    paper_bgcolor="white",
)
st.plotly_chart(fig2, use_container_width=True)

# ── LSTM 예측 ─────────────────────────────────────────
st.markdown("---")
st.subheader("🤖 LSTM 예측")

if st.button("🚀 LSTM 모델 학습 & 예측 시작"):
    with st.spinner("모델 학습 중... (1~2분 소요)"):
        X_train, X_test, y_train, y_test, scaler, split = preprocess_data(df, seq_length)
        model = build_model(seq_length)
        history = train_model(model, X_train, y_train)
        predictions = predict(model, X_test, scaler)
        actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    st.success("✅ 학습 완료!")

    col1, col2 = st.columns(2)

    with col1:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            y=actual.flatten(), name="실제 주가",
            line=dict(color="#667eea", width=2)
        ))
        fig3.add_trace(go.Scatter(
            y=predictions.flatten(), name="예측 주가",
            line=dict(color="#ff6b6b", width=2)
        ))
        fig3.update_layout(
            title="실제 vs 예측",
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col2:
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(
            y=history.history["loss"], name="Train Loss",
            line=dict(color="#ffd93d", width=2)
        ))
        fig4.add_trace(go.Scatter(
            y=history.history["val_loss"], name="Val Loss",
            line=dict(color="#6bcb77", width=2)
        ))
        fig4.update_layout(
            title="학습 손실 곡선",
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig4, use_container_width=True)

    from sklearn.metrics import mean_squared_error, mean_absolute_error
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mae = mean_absolute_error(actual, predictions)

    col1, col2 = st.columns(2)
    col1.metric("RMSE", f"{rmse:.2f}")
    col2.metric("MAE", f"{mae:.2f}")