
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve
)

# 1. Load dataset
print("Loading PaySim dataset...")

data = pd.read_csv("dataset/processed_transactions.csv")

# 2. Select fraud and normal transactions
fraud = data[data["isFraud"] == 1]

normal = data[data["isFraud"] == 0].sample(
    n=min(200000, (data["isFraud"] == 0).sum()),
    random_state=42
)

data = pd.concat([fraud, normal])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Selected transactions:", len(data))

# 3. Prepare features
X = data[[
    "log_amount",
    "type_encoded",
    "hour"
]].copy()

y = data["isFraud"].astype(int)

# 4. Split into train, validation and test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# 5. Train Random Forest
print("\nTraining fallback model...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 6. Calculate validation scores
val_probabilities = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-8)
)

best_index = np.argmax(f1_scores)
best_threshold = float(thresholds[best_index])

# Create RISK zone
risk_margin = 0.10

normal_threshold = max(
    0.0,
    best_threshold - risk_margin
)

fraud_threshold = best_threshold
print("\n========== FALLBACK THRESHOLDS ==========")

print(f"NORMAL: Below {normal_threshold:.4f}")
print(f"RISK: {normal_threshold:.4f} to below {fraud_threshold:.4f}")
print(f"FRAUD: {fraud_threshold:.4f} and above")

print(f"Best Validation F1: {f1_scores[best_index]:.4f}")

# 7. Evaluate on test data
test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== FALLBACK MODEL RESULTS ==========")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nTest ROC-AUC:")
print(roc_auc_score(y_test, test_probabilities))

# 8. Save model and thresholds
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/fallback_model.pkl"
)

fallback_bundle = {
    "normal_threshold": normal_threshold,
    "fraud_threshold": fraud_threshold,
    "best_threshold": best_threshold,
    "feature_names": [
        "log_amount",
        "type_encoded",
        "hour"
    ],
    "type_mapping": {
        "CASH_IN": 0,
        "CASH_OUT": 1,
        "DEBIT": 2,
        "PAYMENT": 3,
        "TRANSFER": 4
    }
}

joblib.dump(
    fallback_bundle,
    "models/fallback_inference_bundle.pkl"
)

print("\nFallback model saved successfully!")
print("Model: models/fallback_model.pkl")
print("Bundle: models/fallback_inference_bundle.pkl")
