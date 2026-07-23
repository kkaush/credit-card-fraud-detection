# Anomaly Detection in Credit Card Transactions

An ANN (Artificial Neural Network) that detects fraudulent credit card
transactions from synthetic transaction data.

## Files
- `generate_data.py` — creates `transactions.csv` (synthetic data)
- `fraud_detection.py` — main pipeline: EDA, preprocessing, ANN training, evaluation
- `app.py` — interactive demo app: enter a transaction, get a live fraud prediction
- `requirements.txt` — Python packages needed

## Running this in VS Code

1. Open VS Code → **File → Open Folder** → select this project folder.
2. Open a terminal inside VS Code: **Terminal → New Terminal**.
3. Make sure the Python extension is installed (VS Code will usually prompt you).
4. In the bottom-right corner, confirm VS Code is using the right Python
   interpreter (the one where you ran `pip install -r requirements.txt`).
5. Run each script using the terminal (same commands as below), or open a
   file and press the ▶ Run button. For `app.py`, you must use the terminal
   command (`streamlit run app.py`) — the ▶ button won't work for Streamlit apps.

## How to run (from any terminal)

1. **Install Python** (3.9–3.11 recommended; TensorFlow doesn't yet support the very latest Python versions).

2. **Open a terminal in this folder** and create a virtual environment (recommended, but optional):
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux
   ```

3. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```

4. **Generate the dataset:**
   ```
   python generate_data.py
   ```
   This creates `transactions.csv` with 20,000 transactions, ~1.5% of which are fraud.

5. **Run the main pipeline:**
   ```
   python fraud_detection.py
   ```
   This will:
   - Print dataset info and class balance
   - Save EDA plots (`eda_class_distribution.png`, `eda_amount_distribution.png`)
   - Train the ANN (prints progress per epoch)
   - Save `training_curve.png`, `confusion_matrix.png`, `roc_curve.png`
   - Print a classification report and ROC-AUC score
   - Save the trained model as `fraud_detection_model.keras`, plus
     `scaler.pkl` and `model_artifacts.json` (needed by the demo app)

6. **Launch the live demo app:**
   ```
   streamlit run app.py
   ```
   This opens a browser window with a simple form: enter an amount, time,
   and location, click "Check Transaction", and see the model's live fraud
   prediction with a probability score. This is the best part to show your
   teacher — it's interactive and demonstrates the model actually working,
   not just numbers in a terminal.

   Try these to get an interesting demo:
   - **Small amount, normal daytime hour** (e.g. ₹50, 2:00 PM) → should predict "Normal"
   - **Large amount, late night** (e.g. ₹800, 2:00 AM) → should predict "Fraud"

Total runtime: usually under a minute on a normal laptop (no GPU needed).

## How to explain this to your teacher

**1. The problem**
Credit card fraud is rare — in this dataset, only 1.5% of transactions are
fraudulent. A model that just guesses "not fraud" every time would be 98.5%
"accurate" but useless. This is the **class imbalance problem**, and it's
the central challenge of the project.

**2. Why a neural network (ANN)**
An ANN can learn non-linear patterns between features (amount, time,
location) and the fraud label, without you having to hand-craft rules like
"flag anything over $500 at 2am." It's a foundational architecture before
moving to more complex fraud-detection models.

**3. The data**
Explain each column:
- `TransactionID`: unique identifier, not used as a feature
- `Amount`: transaction value — fraud tends to skew towards either very
  large amounts or small "test" charges
- `Time`: minute of day — fraud is biased toward unusual hours (built into
  the synthetic generator to mimic real fraud patterns)
- `Location`: transaction city, one-hot encoded for the model
- `Fraud`: the label (0 = normal, 1 = fraud)

**4. Handling the imbalance**
Point to `class_weight_dict` in the code — this tells the network to treat
each fraud example as ~33x more important than a normal one during
training, so it doesn't just learn to ignore the minority class.

**5. Why accuracy isn't the metric you report**
Show the classification report: **precision** (of the transactions flagged
as fraud, how many actually were), **recall** (of all actual fraud, how
many did we catch), and **F1-score** (balance of both). Also show the
**ROC-AUC** score and curve — a single number summarizing how well the
model separates the two classes across all thresholds.

**6. Results to walk through**
- `eda_class_distribution.png` — shows the imbalance visually
- `eda_amount_distribution.png` — shows fraud vs normal amount patterns
- `training_curve.png` — shows the model isn't overfitting (train and
  validation loss both decrease and stay close)
- `confusion_matrix.png` — shows exactly how many frauds were caught vs
  missed, and how many false alarms were raised
- `roc_curve.png` — visual version of the ROC-AUC score

**7. Possible follow-up questions your teacher might ask, and answers**
- *"Why not just use accuracy?"* → Because of the imbalance, accuracy is
  misleadingly high even for a useless model.
- *"What would you do next?"* → Try SMOTE (synthetic oversampling), try
  other models (Random Forest, XGBoost) for comparison, tune the decision
  threshold based on business cost of false positives vs false negatives.
- *"Is this real data?"* → No, it's synthetic data generated to mimic
  realistic fraud patterns, as specified in the project brief. Mention
  that on real datasets (e.g. the public Kaggle credit card fraud dataset)
  the same pipeline would apply with minimal changes.

## Notes
- Every run of `generate_data.py` uses a fixed random seed, so your results
  will be reproducible.
- If numbers look slightly different between runs of `fraud_detection.py`,
  that's normal — neural network training has some randomness in weight
  initialization, even with the same data.
