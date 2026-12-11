
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from torch_geometric.nn import GCNConv

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# -----------------------------------
# 1. Basic setup
# -----------------------------------

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

os.makedirs("models", exist_ok=True)

print("Loading transaction dataset...")

data = pd.read_csv("dataset/processed_transactions.csv")

# Use all fraud records and a sample of normal records
fraud_data = data[data["isFraud"] == 1]

normal_data = data[data["isFraud"] == 0].sample(
    n=min(20000, (data["isFraud"] == 0).sum()),
    random_state=42
)

data = pd.concat(
    [fraud_data, normal_data]
).sample(frac=1, random_state=42).reset_index(drop=True)

print("Selected Transactions:", len(data))

# -----------------------------------
# 2. Create transaction labels
# -----------------------------------

y = data["isFraud"].to_numpy(dtype=np.float32)

# Split transactions before graph construction
indices = np.arange(len(data))

train_idx, remaining_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=y
)

val_idx, test_idx = train_test_split(
    remaining_idx,
    test_size=0.50,
    random_state=42,
    stratify=y[remaining_idx]
)

print("Training Transactions:", len(train_idx))
print("Validation Transactions:", len(val_idx))
print("Testing Transactions:", len(test_idx))

# -----------------------------------
# 3. Convert accounts into node IDs
# -----------------------------------

senders = data["nameOrig"].astype(str).to_numpy()
receivers = data["nameDest"].astype(str).to_numpy()

accounts = pd.unique(
    np.concatenate([senders, receivers])
)

account_to_id = {
    account: idx
    for idx, account in enumerate(accounts)
}

src = np.array(
    [account_to_id[a] for a in senders],
    dtype=np.int64
)

dst = np.array(
    [account_to_id[a] for a in receivers],
    dtype=np.int64
)

num_nodes = len(accounts)

print("Total Account Nodes:", num_nodes)

# -----------------------------------
# 4. Create node features
# -----------------------------------

# Calculate account activity using TRAINING transactions only
out_count = np.zeros(num_nodes)
in_count = np.zeros(num_nodes)

out_amount = np.zeros(num_nodes)
in_amount = np.zeros(num_nodes)

amounts = data["amount"].to_numpy(dtype=np.float64)

np.add.at(out_count, src[train_idx], 1)
np.add.at(in_count, dst[train_idx], 1)

np.add.at(out_amount, src[train_idx], amounts[train_idx])
np.add.at(in_amount, dst[train_idx], amounts[train_idx])

avg_out_amount = np.divide(
    out_amount,
    out_count,
    out=np.zeros_like(out_amount),
    where=out_count > 0
)

avg_in_amount = np.divide(
    in_amount,
    in_count,
    out=np.zeros_like(in_amount),
    where=in_count > 0
)

node_features = np.column_stack([
    np.log1p(out_count),
    np.log1p(in_count),
    np.log1p(out_amount),
    np.log1p(in_amount),
    np.log1p(avg_out_amount),
    np.log1p(avg_in_amount)
])

node_scaler = StandardScaler()
node_features = node_scaler.fit_transform(node_features)

x = torch.tensor(
    node_features,
    dtype=torch.float32,
    device=device
)

# -----------------------------------
# 5. Create training graph
# -----------------------------------

# Only training transactions are used
# for message passing.
# Add reverse edges to represent both directions.

train_src = src[train_idx]
train_dst = dst[train_idx]

edge_index = np.concatenate([
    np.stack([train_src, train_dst]),
    np.stack([train_dst, train_src])
], axis=1)

edge_index = torch.tensor(
    edge_index,
    dtype=torch.long,
    device=device
)

# -----------------------------------
# 6. Prepare transaction features
# -----------------------------------

edge_features = np.column_stack([
    np.log1p(amounts),
    data["type_encoded"].to_numpy(dtype=np.float64),
    data["hour"].to_numpy(dtype=np.float64)
])

edge_scaler = StandardScaler()

edge_scaler.fit(edge_features[train_idx])

edge_features = edge_scaler.transform(edge_features)

edge_features = torch.tensor(
    edge_features,
    dtype=torch.float32,
    device=device
)

y_tensor = torch.tensor(
    y,
    dtype=torch.float32,
    device=device
)

src_tensor = torch.tensor(src, dtype=torch.long, device=device)
dst_tensor = torch.tensor(dst, dtype=torch.long, device=device)

# -----------------------------------
# 7. Define GNN architecture
# -----------------------------------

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

        # First GCN layer
        h = self.conv1(x, edge_index)
        h = torch.relu(h)

        # Second GCN layer
        h = self.conv2(h, edge_index)
        h = torch.relu(h)

        # Get sender and receiver embeddings
        sender_embedding = h[src]
        receiver_embedding = h[dst]

        # Combine account and transaction features
        combined = torch.cat([
            sender_embedding,
            receiver_embedding,
            edge_attr
        ], dim=1)

        # Predict fraud score
        output = self.classifier(combined)

        return output.squeeze(1)


# -----------------------------------
# 8. Initialize model
# -----------------------------------

model = FraudGNN().to(device)

# Handle class imbalance
positive_count = y_tensor[train_idx].sum()
negative_count = len(train_idx) - positive_count

pos_weight = negative_count / positive_count

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=0.0001
)

print("\nGNN Model Initialized!")
print("Training GNN...")

# -----------------------------------
# 
# -----------------------------------
# 9. Train GNN model
# -----------------------------------

best_auc = -1

for epoch in range(1, 21):

    model.train()
    optimizer.zero_grad()

    train_output = model(
        x,
        edge_index,
        src_tensor[train_idx],
        dst_tensor[train_idx],
        edge_features[train_idx]
    )

    loss = criterion(
        train_output,
        y_tensor[train_idx]
    )

    loss.backward()
    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_output = model(
            x,
            edge_index,
            src_tensor[val_idx],
            dst_tensor[val_idx],
            edge_features[val_idx]
        )

        val_probability = torch.sigmoid(val_output)

        val_auc = roc_auc_score(
            y[val_idx],
            val_probability.cpu().numpy()
        )

    print(
        f"Epoch {epoch}/20 | "
        f"Loss: {loss.item():.4f} | "
        f"Validation AUC: {val_auc:.4f}"
    )

    if val_auc > best_auc:

        best_auc = val_auc

        torch.save(
            model.state_dict(),
            "models/gnn_model.pth"
        )


# -----------------------------------
# 10. Load Best Model
# -----------------------------------

model.load_state_dict(
    torch.load(
        "models/gnn_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()


# -----------------------------------
# 11. Calculate Best Threshold
# -----------------------------------

from sklearn.metrics import precision_recall_curve

with torch.no_grad():

    val_output = model(
        x,
        edge_index,
        src_tensor[val_idx],
        dst_tensor[val_idx],
        edge_features[val_idx]
    )

    val_probability = torch.sigmoid(
        val_output
    ).cpu().numpy()

precision, recall, thresholds = precision_recall_curve(
    y[val_idx],
    val_probability
)

# Calculate F1 score for each threshold
f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-8)
)

best_index = np.argmax(f1_scores)

best_threshold = float(thresholds[best_index])

# Create a middle RISK zone
risk_margin = 0.10

normal_threshold = max(
    0.0,
    best_threshold - risk_margin
)

fraud_threshold = min(
    1.0,
    best_threshold + risk_margin
)

print("\n========== ALERT THRESHOLDS ==========")

print(
    f"NORMAL: Below {normal_threshold * 100:.2f}%"
)

print(
    f"RISK: {normal_threshold * 100:.2f}% "
    f"to below {fraud_threshold * 100:.2f}%"
)

print(
    f"FRAUD: {fraud_threshold * 100:.2f}% and above"
)

print(
    f"Best Validation F1: {f1_scores[best_index]:.4f}"
)


# -----------------------------------
# 12. Test Best Model
# -----------------------------------

with torch.no_grad():

    test_output = model(
        x,
        edge_index,
        src_tensor[test_idx],
        dst_tensor[test_idx],
        edge_features[test_idx]
    )

    test_probability = torch.sigmoid(
        test_output
    ).cpu().numpy()

# Binary evaluation using validation-selected threshold
test_prediction = (
    test_probability >= best_threshold
).astype(int)

print("\n========== GNN RESULTS ==========")

print("\nClassification Report:")

print(
    classification_report(
        y[test_idx],
        test_prediction,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y[test_idx],
        test_prediction
    )
)

print("\nTest ROC-AUC:")

print(
    roc_auc_score(
        y[test_idx],
        test_probability
    )
)

print("\nBest Validation ROC-AUC:", best_auc)


# -----------------------------------
# 13. Save GNN Inference Data
# -----------------------------------

inference_data = {

    "account_to_id": account_to_id,

    "node_features": x.cpu().numpy(),

    "edge_index": edge_index.cpu().numpy(),

    "node_scaler": node_scaler,

    "edge_scaler": edge_scaler,

    "num_nodes": num_nodes,

    "feature_names": [
        "log_amount",
        "type_encoded",
        "hour"
    ],

    "alert_thresholds": {
        "normal": normal_threshold,
        "fraud": fraud_threshold,
        "best_binary_threshold": best_threshold
    }
}

joblib.dump(
    inference_data,
    "models/gnn_inference_bundle.pkl"
)

print("\nGNN Model Saved Successfully!")

print("GNN Inference Data Saved Successfully!")
