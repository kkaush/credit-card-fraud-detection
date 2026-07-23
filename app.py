"""
app.py
-------
A simple interactive UI for the Credit Card Fraud Detection ANN.

Enter transaction details, click "Check Transaction", and see the
model's live fraud prediction with a probability score.

Run with:
    streamlit run app.py

Requires that fraud_detection.py has already been run once, so that
fraud_detection_model.keras, scaler.pkl, and model_artifacts.json exist.
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="centered")

# ----------------------------------------------------------------
# Load trained model + preprocessing artifacts (cached so it only
# loads once, not on every button click)
# ----------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("fraud_detection_model.keras")
    scaler = joblib.load("scaler.pkl")
    with open("model_artifacts.json") as f:
        info = json.load(f)
    return model, scaler, info["feature_names"], info["locations"]

try:
    model, scaler, feature_names, locations = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Please run `python fraud_detection.py` "
        "first to train the model and generate the required files, "
        "then restart this app."
    )
    st.stop()

# ----------------------------------------------------------------
# UI
# ----------------------------------------------------------------
st.title("💳 Credit Card Fraud Detector")
st.write(
    "Enter the details of a transaction below. The trained neural "
    "network will predict whether it looks like fraud."
)

col1, col2 = st.columns(2)

with col1:
    amount = st.number_input(
        "Transaction Amount (₹ or $)",
        min_value=0.0, max_value=100000.0, value=100.0, step=10.0
    )
    location = st.selectbox("Location", locations)

with col2:
    hour = st.slider("Hour of day", 0, 23, 14)
    minute = st.slider("Minute", 0, 59, 0)

time_in_minutes = hour * 60 + minute
st.caption(f"Time of transaction: {hour:02d}:{minute:02d}  ({time_in_minutes} minutes since midnight)")

if st.button("🔍 Check Transaction", type="primary"):
    # Build a single-row dataframe matching the training format
    row = pd.DataFrame([{"Amount": amount, "Time": time_in_minutes, "Location": location}])
    row_encoded = pd.get_dummies(row, columns=["Location"])

    # Align columns exactly with what the model was trained on
    # (add any missing one-hot columns as 0, drop extras, keep order)
    row_final = row_encoded.reindex(columns=feature_names, fill_value=0)

    row_scaled = scaler.transform(row_final)
    fraud_probability = float(model.predict(row_scaled, verbose=0).ravel()[0])

    st.divider()
    st.subheader("Result")

    st.metric("Fraud Probability", f"{fraud_probability * 100:.1f}%")
    st.progress(min(max(fraud_probability, 0.0), 1.0))

    if fraud_probability >= 0.5:
        st.error("⚠️ This transaction looks like **FRAUD**.")
    else:
        st.success("✅ This transaction looks **normal**.")

    with st.expander("See what was sent to the model"):
        st.write("Raw input:", row.to_dict(orient="records")[0])
        st.write("Encoded & scaled feature vector:", row_scaled.tolist())

st.divider()
st.caption(
    "Note: this model was trained on synthetic data with patterns such as "
    "very large amounts or late-night transactions being more fraud-prone. "
    "Try entering a large amount (e.g. 800) at a late hour (e.g. 2 AM) to "
    "see a high fraud probability, versus a small amount at a normal hour."
)
