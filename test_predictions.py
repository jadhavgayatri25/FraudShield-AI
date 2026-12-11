
import pandas as pd
import joblib

from prediction import predict_transaction

bundle = joblib.load("models/gnn_inference_bundle.pkl")
account_to_id = bundle["account_to_id"]

df = pd.read_csv("dataset/processed_transactions.csv")

# Keep only transactions with known accounts
df = df[
    df["nameOrig"].isin(account_to_id)
    & df["nameDest"].isin(account_to_id)
]

# Select 10 normal and 10 fraud transactions
normal = df[df["isFraud"] == 0].sample(
    n=10, random_state=42
)

fraud = df[df["isFraud"] == 1].sample(
    n=10, random_state=42
)

test_data = pd.concat([normal, fraud])

type_mapping = {
    0: "CASH_IN",
    1: "CASH_OUT",
    2: "DEBIT",
    3: "PAYMENT",
    4: "TRANSFER"
}

results = []

for _, row in test_data.iterrows():

    probability = predict_transaction(
        row["nameOrig"],
        row["nameDest"],
        float(row["amount"]),
        type_mapping[int(row["type_encoded"])],
        int(row["step"]) % 24
    )

    if isinstance(probability, dict):
        probability = probability.get(
            "fraud_probability",
            probability.get("probability")
        )
    elif isinstance(probability, (tuple, list)):
        probability = probability[0]

    probability = float(probability)

    if probability > 1:
        probability /= 100

    results.append({
        "Actual": "FRAUD" if row["isFraud"] == 1 else "NORMAL",
        "Fraud Probability": round(probability * 100, 2)
    })

result_df = pd.DataFrame(results)

print("\n===== GNN MODEL TEST =====")
print(result_df.to_string(index=False))

print("\n===== AVERAGE PROBABILITY =====")
print(result_df.groupby("Actual")["Fraud Probability"].mean())
