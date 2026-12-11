
import pandas as pd
import joblib

# Load trained account mapping
bundle = joblib.load("models/gnn_inference_bundle.pkl")
account_to_id = bundle["account_to_id"]

type_mapping = {
    0: "CASH_IN",
    1: "CASH_OUT",
    2: "DEBIT",
    3: "PAYMENT",
    4: "TRANSFER"
}

found = {}

# Read dataset in smaller parts
for chunk in pd.read_csv(
    "dataset/processed_transactions.csv",
    chunksize=100000
):

    for label in [0, 1]:

        if label in found:
            continue

        candidates = chunk[
            chunk["isFraud"].astype(int) == label
        ]

        for _, row in candidates.iterrows():

            sender = row["nameOrig"]
            receiver = row["nameDest"]

            # Only use accounts known to the GNN
            if (
                sender in account_to_id
                and receiver in account_to_id
            ):

                found[label] = {
                    "Sender": sender,
                    "Receiver": receiver,
                    "Amount": float(row["amount"]),
                    "Type": type_mapping[int(row["type_encoded"])],
                    "Hour": int(row["step"]) % 24,
                    "Actual Label": (
                        "NORMAL" if label == 0 else "FRAUD"
                    )
                }

                break

    if len(found) == 2:
        break

print("\n===== SAMPLE TRANSACTIONS =====")

for label in [0, 1]:

    if label in found:
        print("\n", found[label])
    else:
        print("\nNo matching transaction found for:", label)
