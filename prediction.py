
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
# 2. GNN MODEL ARCHITECTURE
# ==========================================

class FraudGNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GCNConv(6, 16)
        self.conv2 = GCNConv(16, 16)

        self.classifier = nn.Sequential(
            nn.Linear(35, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x, edge_index, src, dst, edge_attr):

        x = self.conv1(x, edge_index)
        x = torch.relu(x)

        x = self.conv2(x, edge_index)
        x = torch.relu(x)

        sender_embedding = x[src]
        receiver_embedding = x[dst]

        combined = torch.cat(
            [sender_embedding, receiver_embedding, edge_attr],
            dim=1
        )

        return self.classifier(combined).squeeze(1)


# ==========================================
# 3. LOAD GNN BUNDLE
# ==========================================

gnn_bundle = joblib.load(
    "models/gnn_inference_bundle.pkl"
)

account_to_id = gnn_bundle["account_to_id"]

node_features = gnn_bundle["node_features"]

edge_index_data = gnn_bundle["edge_index"]

edge_scaler = gnn_bundle["edge_scaler"]


# Read thresholds from nested dictionary

alert_thresholds = gnn_bundle["alert_thresholds"]

print("GNN Alert Thresholds:", alert_thresholds)

NORMAL_THRESHOLD = float(
    alert_thresholds["normal"]
)

FRAUD_THRESHOLD = float(
    alert_thresholds["fraud"]
)


# ==========================================
# 4. PREPARE GNN TENSORS
# ==========================================

x = torch.tensor(
    node_features,
    dtype=torch.float32,
    device=device
)

edge_index = torch.tensor(
    edge_index_data,
    dtype=torch.long,
    device=device
)


# ==========================================
# 5. LOAD GNN MODEL
# ==========================================

model = FraudGNN().to(device)

model.load_state_dict(
    torch.load(
        "models/gnn_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("GNN Model Loaded Successfully!")


# ==========================================
# 6. LOAD RANDOM FOREST FALLBACK
# ==========================================

fallback_model = joblib.load(
    "models/fallback_model.pkl"
)

fallback_bundle = joblib.load(
    "models/fallback_inference_bundle.pkl"
)

FALLBACK_NORMAL_THRESHOLD = float(
    fallback_bundle["normal_threshold"]
)

FALLBACK_FRAUD_THRESHOLD = float(
    fallback_bundle["fraud_threshold"]
)

fallback_type_mapping = fallback_bundle["type_mapping"]

print("Fallback Random Forest Loaded Successfully!")


# ==========================================
# 7. GNN CLASSIFICATION
# ==========================================

def classify_transaction(probability):

    if probability < NORMAL_THRESHOLD:
        return "NORMAL"

    elif probability < FRAUD_THRESHOLD:
        return "RISK"

    else:
        return "FRAUD"


# ==========================================
# 8. FALLBACK CLASSIFICATION
# ==========================================

def classify_fallback_transaction(probability):

    if probability < FALLBACK_NORMAL_THRESHOLD:
        return "NORMAL"

    elif probability < FALLBACK_FRAUD_THRESHOLD:
        return "RISK"

    else:
        return "FRAUD"


# ==========================================
# 9. PREDICT TRANSACTION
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

    amount = float(amount)
    hour = int(hour)

    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Invalid transaction amount.")

    if not 0 <= hour <= 23:
        raise ValueError("Hour must be between 0 and 23.")

    transaction_type = str(
        transaction_type
    ).strip().upper()

    type_mapping = {
        "CASH_IN": 0,
        "CASH_OUT": 1,
        "DEBIT": 2,
        "PAYMENT": 3,
        "TRANSFER": 4
    }

    if transaction_type not in type_mapping:
        raise ValueError("Invalid transaction type.")

    # Check whether both accounts exist in GNN graph

    known_accounts = (
        sender in account_to_id
        and receiver in account_to_id
    )

    # ======================================
    # UNKNOWN ACCOUNTS - RANDOM FOREST
    # ======================================

    if not known_accounts:

        raw_features = np.array([[
            np.log1p(amount),
            fallback_type_mapping[transaction_type],
            hour
        ]])

        probability = float(
            fallback_model.predict_proba(
                raw_features
            )[0][1]
        )

        alert = classify_fallback_transaction(
            probability
        )

        return probability, alert

    # ======================================
    # KNOWN ACCOUNTS - GNN
    # ======================================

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

        probability = torch.sigmoid(
            output
        ).item()

    alert = classify_transaction(probability)

    return probability, alert


# ==========================================
# 10. TEST BOTH MODELS
# ==========================================

if __name__ == "__main__":

    print("\n========== GNN TEST ==========")

    known_accounts = list(account_to_id.keys())

    if len(known_accounts) >= 2:

        result = predict_transaction(
            known_accounts[0],
            known_accounts[1],
            5000,
            "TRANSFER",
            14
        )

        print("Known Account Result:", result)

    print("\n========== FALLBACK TEST ==========")

    result = predict_transaction(
        "NEW_SENDER_001",
        "NEW_RECEIVER_001",
        5000,
        "TRANSFER",
        14
    )

    print("Unknown Account Result:", result)
