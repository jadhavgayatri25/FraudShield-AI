
import pandas as pd

# Load the transaction dataset
file_path = "dataset/PS_20174392719_1491204439457_log.csv"

data = pd.read_csv(file_path)

# Display first 5 transactions
print("First 5 Transactions:")
print(data.head())

# Display dataset information
print("\nDataset Shape:")
print(data.shape)

# Display column names
print("\nColumn Names:")
print(data.columns.tolist())

# Check fraud and normal transactions
print("\nFraud Distribution:")
print(data["isFraud"].value_counts())
