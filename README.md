# 📈 Stock Price Prediction (LSTM)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
</p>

<p align="center">
  TensorFlow LSTM 기반 주식 가격 예측 시스템<br/>
  Yahoo Finance 실제 데이터 → 시계열 분석 → LSTM 예측
</p>

---

## 📊 결과

| 지표 | 수치 |
|------|------|
| RMSE | 11.61 |
| MAE | 9.56 |
| 모델 | LSTM (2 layers) |
| 데이터 | Yahoo Finance 실제 주가 |

---

## 🎯 주요 기능

- 📈 **실시간 주가 데이터** — Yahoo Finance API
- 📉 **이동평균 분석** — MA20, MA50, MA200
- 🤖 **LSTM 예측** — TensorFlow/Keras
- 📊 **인터랙티브 차트** — Plotly

---

## ⚙️ Setup

```bash
git clone https://github.com/wwnsgh0622-sys/stock-prediction.git
cd stock-prediction
python -m venv stock-env
stock-env\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Run

```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack

- **딥러닝**: TensorFlow, Keras (LSTM)
- **데이터**: yfinance (Yahoo Finance)
- **시각화**: Plotly, Streamlit
- **전처리**: Scikit-learn (MinMaxScaler)

---

## 👤 Author

**문준호** · [wwnsgh0622-sys](https://github.com/wwnsgh0622-sys)
Chung-Ang University, Software Engineering
📧 wwnsgh0622@gmail.com