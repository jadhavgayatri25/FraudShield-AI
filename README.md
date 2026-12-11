# FraudShield AI – GNN-Based Financial Fraud Detection System

## Project Overview
FraudShield AI is a Graph Neural Network (GNN)-based financial fraud detection system that analyzes financial transactions and identifies potentially fraudulent activities.

It uses account relationships and transaction details to classify transactions as NORMAL, RISK, or FRAUD.

## Features
- Financial transaction data preprocessing
- Exploratory Data Analysis (EDA)
- Random Forest baseline model
- Transaction graph construction using NetworkX
- Graph Neural Network using GCN
- Transaction-level fraud prediction
- NORMAL, RISK and FRAUD alerts
- Interactive Streamlit dashboard
- Transaction analytics and confusion matrix
- Transaction history and CSV download

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- PyTorch Geometric
- NetworkX
- Streamlit
- Plotly
- Matplotlib

## Dataset
This project uses the PaySim financial transaction dataset.

Dataset source: https://www.kaggle.com/datasets/ealaxi/paysim1

Download the dataset separately and place the original CSV file inside the `dataset/` folder before running preprocessing.

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 83% |
| Precision (Fraud) | 70% |
| Recall (Fraud) | 71% |
| F1-score (Fraud) | 71% |
| Test ROC-AUC | 84.44% |

These results are from the project's sampled test dataset and should not be interpreted as production performance.

## Project Structure

```text
FraudShield_AI/
│
├── dataset/
├── models/
├── app.py
├── prediction.py
├── preprocessing.py
├── eda.py
├── check_dataset.py
├── train_baseline.py
├── graph_builder.py
├── visualize_graph.py
├── train_gnn.py
├── sample_transactions.py
├── test_predictions.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FraudShield_AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Install PyTorch and PyTorch Geometric using the official installation instructions if needed.

### 5. Run the application

After downloading the dataset and obtaining the required trained model files:

```bash
python -m streamlit run app.py
```

## Model Architecture

The project uses a Graph Convolutional Network (GCN).

Account nodes represent transaction participants, and directed edges represent financial transactions.

Node features include:
- Outgoing transaction count
- Incoming transaction count
- Total outgoing amount
- Total incoming amount
- Average outgoing amount
- Average incoming amount

Transaction features include amount, transaction type and hour.

## Limitations
- Uses a sampled PaySim dataset.
- Requires known accounts in the training graph for current inference.
- Uses a fixed training graph rather than dynamically updating the graph for every new transaction.
- Requires further testing on real-world transaction data before production use.

## Future Enhancements
- Real-time transaction monitoring
- Dynamic graph updates
- Improved fraud detection models
- Model explainability
- Cloud deployment

## Author
Developed as an academic AI & Data Science project.

**FraudShield AI – Detecting Financial Fraud Through Graph Intelligence.**



## 📸 Project Screenshots

### 1. Main Dashboard
![Main Dashboard](screenshots/dashboard_main.png)

### 2. Transaction Analytics
![Transaction Analytics](screenshots/graph.png)

### 3. Model Performance
![Model Performance](screenshots/model_performance.png)

### 4. Transaction History
![Transaction History](screenshots/history.png)
