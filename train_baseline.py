
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load processed dataset
data = pd.read_csv("dataset/processed_transactions.csv")

print("Dataset Loaded Successfully!")

# 2. Use a smaller sample to reduce RAM usage
# Keep all fraud records and sample normal records
fraud_data = data[data["isFraud"] == 1]
normal_data = data[data["isFraud"] == 0]

normal_sample = normal_data.sample(
    n=min(200000, len(normal_data)),
    random_state=42
)

sample_data = pd.concat(
    [fraud_data, normal_sample]
).sample(frac=1, random_state=42).reset_index(drop=True)

print("Sample Dataset Shape:", sample_data.shape)

# 3. Select input features
X = sample_data[
    ["step", "type_encoded", "amount", "log_amount", "hour"]
]

# 4. Select target
y = sample_data["isFraud"].astype("int8")

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Create a lightweight Random Forest
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=1,
    class_weight="balanced"
)

# 7. Train model
print("\nTraining Random Forest Model...")
model.fit(X_train, y_train)

# 8. Make predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 9. Evaluate model
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_probability))

# 10. Save model
joblib.dump(model, "models/baseline_model.pkl")

print("\nRandom Forest Model Saved Successfully!")
