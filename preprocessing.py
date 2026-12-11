
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# 1. Load dataset
file_path = "dataset/PS_20174392719_1491204439457_log.csv"
data = pd.read_csv(file_path)

print("Original Dataset Shape:", data.shape)

# 2. Remove duplicate records
data = data.drop_duplicates()

# 3. Remove rows with missing values
data = data.dropna()

# 4. Convert transaction type into numerical values
encoder = LabelEncoder()
data["type_encoded"] = encoder.fit_transform(data["type"])

# 5. Create new features
data["log_amount"] = data["amount"].apply(
    lambda x: __import__("numpy").log1p(x)
)

# 6. Create transaction time feature
data["hour"] = data["step"] % 24

# 7. Select useful columns
selected_columns = [
    "step",
    "type_encoded",
    "amount",
    "log_amount",
    "hour",
    "nameOrig",
    "nameDest",
    "isFraud"
]

processed_data = data[selected_columns].copy()

# 8. Save processed dataset
processed_data.to_csv(
    "dataset/processed_transactions.csv",
    index=False
)

print("\nPreprocessing Completed Successfully!")
print("Processed Dataset Shape:", processed_data.shape)
print("\nFirst 5 Processed Records:")
print(processed_data.head())

print("\nProcessed file saved successfully!")
