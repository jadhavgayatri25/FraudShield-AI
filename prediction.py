
import os
import joblib
import numpy as np
import torch
import torch.nn as nn

from torch_geometric.nn import GCNConv


# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device("cpu")


# ==========================================
# 2. DEFINE GNN ARCHITECTURE
# ==========================================

class FraudGNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GCNConv(6, 16)
        self.conv2 = GCNConv(16, 16)

        self.classifier = nn.Sequential(
            nn.Linear(16 + 16 + 3, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x, edge_index, src, dst, edge_attr):

        h = self.conv1(x, edge_index)
        h = torch.relu(h)

        h = self.conv2(h, edge_index)
        h = torch.relu(h)

        sender_embedding = h[src]
        receiver_embedding = h[dst]

        combined = torch.cat(
            [sender_embedding, receiver_embedding, edge_attr],
            dim=1
        )

        return self.classifier(combined).squeeze(1)


# ==========================================
# 3. LOAD SAVED MODEL AND BUNDLE
# ==========================================

bundle_path = "models/gnn_inference_bundle.pkl"
model_path = "models/gnn_model.pth"

if not os.path.exists(bundle_path):
    raise FileNotFoundError(
        "Inference bundle missing. Run python train_gnn.py first."
    )

if not os.path.exists(model_path):
    raise FileNotFoundError(
        "GNN model missing. Run python train_gnn.py first."
    )

bundle = joblib.load(bundle_path)

account_to_id = bundle["account_to_id"]

x = torch.tensor(
    bundle["node_features"],
    dtype=torch.float32,
    device=device
)

edge_index = torch.tensor(
    bundle["edge_index"],
    dtype=torch.long,
    device=device
)

edge_scaler = bundle["edge_scaler"]


# ==========================================
# 4. LOAD NEW ALERT THRESHOLDS
# ==========================================

thresholds = bundle["alert_thresholds"]

NORMAL_THRESHOLD = float(thresholds["normal"])
FRAUD_THRESHOLD = float(thresholds["fraud"])

print("\nFraudShield AI Alert Thresholds")
print("--------------------------------")

print(
    f"NORMAL: Below {NORMAL_THRESHOLD * 100:.2f}%"
)

print(
    f"RISK: {NORMAL_THRESHOLD * 100:.2f}% "
    f"to below {FRAUD_THRESHOLD * 100:.2f}%"
)

print(
    f"FRAUD: {FRAUD_THRESHOLD * 100:.2f}% and above"
)


# ==========================================
# 5. LOAD TRAINED GNN
# ==========================================

model = FraudGNN().to(device)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
)

model.eval()


# ==========================================
# 6. CLASSIFY TRANSACTION
# ==========================================

def classify_transaction(probability):

    if probability < NORMAL_THRESHOLD:
        return "NORMAL"

    elif probability < FRAUD_THRESHOLD:
        return "RISK"

    else:
        return "FRAUD"


# ==========================================
# 7. PREDICT TRANSACTION
# ==========================================

def predict_transaction(
    sender,
    receiver,
    amount,
    transaction_type,
    hour
):

    sender = str(sender).strip()
    receiver = str(receiver).strip()

    if sender not in account_to_id:
        raise ValueError(
            "Unknown sender account in training graph."
        )

    if receiver not in account_to_id:
        raise ValueError(
            "Unknown receiver account in training graph."
        )

    if amount < 0 or not 0 <= hour <= 23:
        raise ValueError(
            "Invalid transaction amount or hour."
        )

    type_mapping = {
        "CASH_IN": 0,
        "CASH_OUT": 1,
        "DEBIT": 2,
        "PAYMENT": 3,
        "TRANSFER": 4
    }

    if transaction_type not in type_mapping:
        raise ValueError("Invalid transaction type.")

    sender_id = account_to_id[sender]
    receiver_id = account_to_id[receiver]

    raw_features = np.array([[
        np.log1p(amount),
        type_mapping[transaction_type],
        hour
    ]])

    scaled_features = edge_scaler.transform(
        raw_features
    )

    edge_attr = torch.tensor(
        scaled_features,
        dtype=torch.float32,
        device=device
    )

    src = torch.tensor(
        [sender_id],
        dtype=torch.long,
        device=device
    )

    dst = torch.tensor(
        [receiver_id],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        output = model(
            x,
            edge_index,
            src,
            dst,
            edge_attr
        )

        probability = torch.sigmoid(output).item()

    alert = classify_transaction(probability)

    return probability, alert


# ==========================================
# 8. TEST PREDICTION
# ==========================================

if __name__ == "__main__":

    print("\nFraudShield AI - GNN Prediction System")
    print("-------------------------------------")

    accounts = list(account_to_id.keys())

    sender = accounts[0]
    receiver = accounts[1]

    probability, alert = predict_transaction(
        sender=sender,
        receiver=receiver,
        amount=5000,
        transaction_type="TRANSFER",
        hour=14
    )

    print("\nTransaction Details")

    print("Sender:", sender)
    print("Receiver:", receiver)
    print("Amount: ₹5000")
    print("Transaction Type: TRANSFER")

    print(
        f"Fraud Probability: {probability * 100:.2f}%"
    )

    print("Alert:", alert)
