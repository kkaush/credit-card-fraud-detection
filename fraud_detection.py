"""
fraud_detection.py
--------------------
Anomaly Detection in Credit Card Transactions
Trains an Artificial Neural Network (ANN) to classify transactions
as Fraud (1) or Not Fraud (0).

Steps:
  1. Load data
  2. Exploratory Data Analysis (EDA)
  3. Preprocessing (scaling, encoding, train/test split)
  4. Handle class imbalance (class weights)
  5. Build & train ANN (Keras)
  6. Evaluate with metrics suited to imbalanced data
     (precision, recall, F1, confusion matrix, ROC-AUC)

Run generate_data.py first to create transactions.csv.
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ----------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------
df = pd.read_csv("transactions.csv")
print("Shape of dataset:", df.shape)
print(df.head())
print(df.info())

# ----------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ----------------------------------------------------------------
print("\nMissing values per column:\n", df.isnull().sum())

fraud_counts = df["Fraud"].value_counts()
print("\nClass distribution:\n", fraud_counts)
print(f"Fraud percentage: {df['Fraud'].mean() * 100:.3f}%")

# Plot 1: class imbalance
plt.figure(figsize=(5, 4))
fraud_counts.plot(kind="bar", color=["steelblue", "crimson"])
plt.xticks([0, 1], ["Not Fraud", "Fraud"], rotation=0)
plt.title("Class Distribution (highly imbalanced)")
plt.ylabel("Number of transactions")
plt.tight_layout()
plt.savefig("eda_class_distribution.png", dpi=150)
plt.close()

# Plot 2: amount distribution, fraud vs non-fraud
plt.figure(figsize=(6, 4))
plt.hist(df[df.Fraud == 0]["Amount"], bins=50, alpha=0.6, label="Not Fraud", density=True)
plt.hist(df[df.Fraud == 1]["Amount"], bins=50, alpha=0.6, label="Fraud", density=True)
plt.xlabel("Transaction Amount")
plt.ylabel("Density")
plt.title("Amount Distribution: Fraud vs Not Fraud")
plt.legend()
plt.tight_layout()
plt.savefig("eda_amount_distribution.png", dpi=150)
plt.close()

print("\nSaved EDA plots: eda_class_distribution.png, eda_amount_distribution.png")

# ----------------------------------------------------------------
# 3. PREPROCESSING
# ----------------------------------------------------------------
# One-hot encode Location
df_encoded = pd.get_dummies(df, columns=["Location"], drop_first=True)

X = df_encoded.drop(columns=["TransactionID", "Fraud"])
y = df_encoded["Fraud"]

feature_names = X.columns.tolist()

# Stratified split keeps the same fraud ratio in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale numeric features (Amount, Time). Scaling is fit on train only
# to avoid leaking test-set information into training.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTrain shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
print(f"Fraud ratio in train: {y_train.mean():.4f}, in test: {y_test.mean():.4f}")

# ----------------------------------------------------------------
# 4. HANDLE CLASS IMBALANCE
# ----------------------------------------------------------------
# Fraud is rare, so we tell the network to "pay more attention" to
# fraud examples by weighting the loss per class.
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, weights))
print("\nClass weights used to counter imbalance:", class_weight_dict)

# ----------------------------------------------------------------
# 5. BUILD & TRAIN THE ANN
# ----------------------------------------------------------------
n_features = X_train_scaled.shape[1]

model = keras.Sequential([
    layers.Input(shape=(n_features,)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid")   # binary output: probability of fraud
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[keras.metrics.Precision(name="precision"),
             keras.metrics.Recall(name="recall"),
             "accuracy"]
)

model.summary()

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    verbose=1
)

# Plot training curves
plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.close()
print("Saved training_curve.png")

# ----------------------------------------------------------------
# 6. EVALUATE THE MODEL
# ----------------------------------------------------------------
y_pred_proba = model.predict(X_test_scaled).ravel()
y_pred = (y_pred_proba >= 0.5).astype(int)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=["Not Fraud", "Fraud"]))

auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC Score: {auc:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Fraud", "Fraud"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()
print("Saved roc_curve.png")

# Save the trained model for later use / demo
model.save("fraud_detection_model.keras")
print("\nModel saved as fraud_detection_model.keras")

# Save the scaler + feature schema so the demo app (app.py) can turn a
# single new transaction into the exact same input format the model expects.
joblib.dump(scaler, "scaler.pkl")
artifact_info = {
    "feature_names": feature_names,          # column order the model expects
    "locations": sorted(df["Location"].unique().tolist())  # all known locations
}
with open("model_artifacts.json", "w") as f:
    json.dump(artifact_info, f, indent=2)
print("Saved scaler.pkl and model_artifacts.json (needed by app.py)")

print("\nDone. All plots and the trained model are saved in this folder.")
