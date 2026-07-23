"""
generate_data.py
-----------------
Creates a synthetic credit card transaction dataset for the
"Anomaly Detection in Credit Card Transactions" project.

Columns: TransactionID, Amount, Time, Location, Fraud

Run this first. It creates transactions.csv in the same folder.
"""

import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(42)

N_SAMPLES = 20000          # total transactions
FRAUD_RATIO = 0.015        # ~1.5% fraud -> realistic imbalance

n_fraud = int(N_SAMPLES * FRAUD_RATIO)
n_normal = N_SAMPLES - n_fraud

locations = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata",
             "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow"]

def make_normal_transactions(n):
    amount = np.random.gamma(shape=2.0, scale=40, size=n)          # mostly small amounts
    time = np.random.randint(0, 24 * 60, size=n)                   # minute of day
    location = np.random.choice(locations, size=n)
    return amount, time, location

def make_fraud_transactions(n):
    # Fraudulent transactions tend to be either very large or happen
    # at unusual hours (late night), giving the model learnable signal.
    amount = np.concatenate([
        np.random.gamma(shape=5.0, scale=150, size=n // 2),   # large amounts
        np.random.gamma(shape=1.0, scale=15, size=n - n // 2)  # or small "test" charges
    ])
    np.random.shuffle(amount)
    # Bias towards late-night minutes (0-4am -> minutes 0-240, or 22-24 -> 1320-1440)
    night_minutes = np.concatenate([
        np.random.randint(0, 240, size=n // 2),
        np.random.randint(1320, 1440, size=n - n // 2)
    ])
    np.random.shuffle(night_minutes)
    location = np.random.choice(locations, size=n)
    return amount, night_minutes, location

normal_amount, normal_time, normal_location = make_normal_transactions(n_normal)
fraud_amount, fraud_time, fraud_location = make_fraud_transactions(n_fraud)

amount = np.concatenate([normal_amount, fraud_amount])
time = np.concatenate([normal_time, fraud_time])
location = np.concatenate([normal_location, fraud_location])
fraud_label = np.array([0] * n_normal + [1] * n_fraud)

df = pd.DataFrame({
    "TransactionID": np.arange(1, N_SAMPLES + 1),
    "Amount": np.round(amount, 2),
    "Time": time,
    "Location": location,
    "Fraud": fraud_label
})

# Shuffle rows so fraud isn't grouped at the end
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df["TransactionID"] = np.arange(1, N_SAMPLES + 1)  # reassign clean IDs after shuffle

df.to_csv("transactions.csv", index=False)

print("Created transactions.csv")
print(f"Total transactions : {N_SAMPLES}")
print(f"Fraud transactions : {n_fraud} ({FRAUD_RATIO*100:.2f}%)")
print(f"Normal transactions: {n_normal}")
print(df.head())
