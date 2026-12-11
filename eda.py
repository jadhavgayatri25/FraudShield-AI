
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load dataset
file_path = "dataset/PS_20174392719_1491204439457_log.csv"
data = pd.read_csv(file_path)

print("Dataset Loaded Successfully!")

# 2. Display dataset information
print("\nDataset Shape:")
print(data.shape)

print("\nDataset Information:")
data.info()

# 3. Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# 4. Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# 5. Check normal and fraud transactions
print("\nTransaction Distribution:")
print(data["isFraud"].value_counts())

# 6. Calculate fraud percentage
fraud_percentage = data["isFraud"].mean() * 100
print("\nFraud Percentage:", round(fraud_percentage, 4), "%")

# 7. Plot fraud distribution
data["isFraud"].value_counts().sort_index().plot(
    kind="bar",
    color=["skyblue", "salmon"]
)

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Type (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 8. Transaction type analysis
print("\nTransaction Types:")
print(data["type"].value_counts())
