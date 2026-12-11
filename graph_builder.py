
import pandas as pd
import networkx as nx

# 1. Load processed transaction data
data = pd.read_csv("dataset/processed_transactions.csv")

print("Dataset Loaded Successfully!")

# 2. Separate fraud and normal transactions
fraud_data = data[data["isFraud"] == 1]
normal_data = data[data["isFraud"] == 0]

# 3. Select all fraud transactions and 20,000 normal transactions
normal_sample = normal_data.sample(
    n=min(20000, len(normal_data)),
    random_state=42
)

graph_data = pd.concat(
    [fraud_data, normal_sample]
).reset_index(drop=True)

print("Transactions selected:", len(graph_data))

# 4. Create a directed multigraph
G = nx.MultiDiGraph()

# 5. Add accounts and transactions
for idx, row in graph_data.iterrows():

    sender = str(row["nameOrig"])
    receiver = str(row["nameDest"])

    G.add_edge(
        sender,
        receiver,
        key=idx,
        amount=float(row["amount"]),
        step=int(row["step"]),
        transaction_type=str(row["type_encoded"]),
        isFraud=int(row["isFraud"])
    )

# 6. Display graph information
print("\nTransaction Graph Created!")

print("Total Accounts (Nodes):", G.number_of_nodes())
print("Total Transactions (Edges):", G.number_of_edges())

print("Graph Directed:", G.is_directed())
print("Graph Type:", type(G).__name__)

# 7. Count fraud and normal edges
fraud_edges = sum(
    1 for _, _, _, attr in G.edges(keys=True, data=True)
    if attr["isFraud"] == 1
)

normal_edges = G.number_of_edges() - fraud_edges

print("\nNormal Transactions:", normal_edges)
print("Fraud Transactions:", fraud_edges)

# 8. Save graph
nx.write_graphml(
    G,
    "dataset/transaction_graph.graphml"
)

print("\nTransaction Graph Saved Successfully!")
