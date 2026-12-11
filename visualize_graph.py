
import networkx as nx
import matplotlib.pyplot as plt

# 1. Load saved transaction graph
G = nx.read_graphml("dataset/transaction_graph.graphml")

print("Transaction Graph Loaded!")

# 2. Select a small subgraph for visualization
# We use only 100 accounts to avoid a crowded graph
nodes = list(G.nodes())[:100]

subgraph = G.subgraph(nodes).copy()

print("Selected Accounts:", subgraph.number_of_nodes())
print("Selected Transactions:", subgraph.number_of_edges())

# 3. Create graph layout
pos = nx.spring_layout(
    subgraph,
    seed=42,
    k=0.5
)

# 4. Separate normal and fraud transactions
normal_edges = []
fraud_edges = []

for u, v, attr in subgraph.edges(data=True):

    if attr["isFraud"] == "1":
        fraud_edges.append((u, v))
    else:
        normal_edges.append((u, v))

# 5. Create figure
plt.figure(figsize=(12, 8))

# 6. Draw account nodes
nx.draw_networkx_nodes(
    subgraph,
    pos,
    node_size=100,
    node_color="skyblue"
)

# 7. Draw normal transactions
nx.draw_networkx_edges(
    subgraph,
    pos,
    edgelist=normal_edges,
    edge_color="blue",
    alpha=0.4,
    width=1
)

# 8. Draw fraud transactions
nx.draw_networkx_edges(
    subgraph,
    pos,
    edgelist=fraud_edges,
    edge_color="red",
    alpha=0.9,
    width=2
)

# 9. Add title and legend
plt.title(
    "FraudShield AI - Transaction Network",
    fontsize=16
)

plt.scatter([], [], color="skyblue", label="Accounts")
plt.plot([], [], color="blue", label="Normal Transactions")
plt.plot([], [], color="red", label="Fraud Transactions")

plt.legend()
plt.axis("off")
plt.tight_layout()

# 10. Save graph image
plt.savefig(
    "dataset/transaction_network.png",
    dpi=300,
    bbox_inches="tight"
)

# 11. Display graph
plt.show()

print("\nGraph Visualization Saved Successfully!")
print("File: dataset/transaction_network.png")
