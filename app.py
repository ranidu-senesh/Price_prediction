import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Vegetable Price Predictor", page_icon="🥕")

import base64, pathlib
_bg = pathlib.Path("background.jpeg")
if _bg.exists():
    _b64 = base64.b64encode(_bg.read_bytes()).decode()
    st.markdown(f"""
    <style>
    .stApp {{
        background: url("data:image/jpeg;base64,{_b64}") center/100% 100% no-repeat fixed;

    }}
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        background: rgba(0, 0, 0, 0.55);
        z-index: 0;
    }}
    section.main > div {{ position: relative; z-index: 1; }}
    .block-container {{
        background: rgba(10, 26, 20, 0.65) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(134, 239, 172, 0.18) !important;
        border-radius: 20px !important;
        padding: 2.5rem 3rem !important;
        box-shadow: 0 8px 40px rgba(0, 0, 0, 0.6) !important;
        margin-top: 2rem !important;
    }}
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource              
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("veg_clean.csv", parse_dates=["date"])


model = load_model()
data = load_data()
vegetables = sorted(data["item_std"].unique())
markets = sorted(data["market"].unique())

st.title("Lanka Sri Lanka Vegetable Price Predictor")
st.write("Estimates the retail price one week ahead.")

vegetable = st.selectbox("Vegetable", vegetables)
market = st.selectbox("Market", markets)

item = data[data["item_std"] == vegetable]
history = item[item["market"] == market].sort_values("date")
latest = history.iloc[-1]
date = latest["date"]

st.caption(f"Latest data: {date:%d %B %Y}")
price = st.number_input(
    "Current price (Rs. per kg or unit)",
    min_value=1.0,
    value=float(latest["price"]),
    step=10.0,
    key=f"{vegetable}-{market}",
)

if st.button("Predict next week's price"):
    # same features that were used in training
    week_ago = date - pd.Timedelta(days=7)
    older = history[(history["date"] <= week_ago)
                    & (history["date"] >= week_ago - pd.Timedelta(days=3))]
    last_week = older["price"].iloc[-1] if len(older) else price

    recent = history[history["date"] > date - pd.Timedelta(days=28)]
    prices = recent["price"].copy()
    prices.iloc[-1] = price
    avg_28 = prices.mean()

    others = item[(item["date"] == date) & (item["market"] != market)]["price"]
    all_markets = list(others) + [price]

    row = pd.DataFrame([{
        "price": price,
        "last_week": last_week,
        "avg_28": avg_28,
        "month": date.month,
        "item_std": vegetable,
        "market": market,
        "ratio_avg": price / avg_28,
        "week_change": price - last_week,
        "week_of_year": date.isocalendar()[1],
        "vs_markets": price - np.mean(all_markets),
    }])
    row["item_std"] = pd.Categorical(row["item_std"], categories=vegetables)
    row["market"] = pd.Categorical(row["market"], categories=markets)

    predicted = price * np.exp(model.predict(row)[0])
    change = (predicted - price) / price * 100

    st.metric("Expected price next week", f"Rs. {predicted:,.0f}",
              f"{change:+.1f}%", delta_color="inverse")
    if change > 3:
        st.warning("The price is likely to rise.")
    elif change < -3:
        st.success("The price is likely to fall.")
    else:
        st.info("The price is likely to stay about the same.")
    st.caption("In testing on 2026 data, the average error was about 15%.")

st.subheader("Price over the last 90 days")
last_90 = history[history["date"] > date - pd.Timedelta(days=90)]
st.line_chart(last_90.set_index("date")["price"])

st.caption("Data: Central Bank of Sri Lanka Daily Price Reports, extracted by "
           "the KaushalyaBLC/sri-lanka-food-prices project.")
