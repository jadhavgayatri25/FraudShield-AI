
import streamlit as st
import pandas as pd
import plotly.express as px

from prediction import (
    predict_transaction,
    NORMAL_THRESHOLD,
    FRAUD_THRESHOLD
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #071426;
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.metric-card {
    background-color: #12243a;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #24415f;
    text-align: center;
}

.metric-value {
    font-size: 30px;
    font-weight: bold;
    color: #38bdf8;
}

.metric-label {
    font-size: 15px;
    color: #cbd5e1;
}

div.stButton > button {
    background-color: #0284c7;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #0369a1;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# 4. HEADER
# ==========================================

st.title("🛡️ FraudShield AI")

st.markdown(
    "### GNN-Based Financial Fraud Detection System"
)

st.caption(
    "AI-powered transaction analysis and fraud risk monitoring"
)

st.divider()


# ==========================================
# 5. TRANSACTION INPUT
# ==========================================

st.subheader("🔍 Transaction Analysis")

col1, col2 = st.columns(2)

with col1:

    sender = st.text_input(
        "Sender Account ID",
        placeholder="Enter sender account ID"
    )

    amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=0.0,
        value=5000.0,
        step=100.0
    )

    transaction_type = st.selectbox(
        "Transaction Type",
        [
            "CASH_IN",
            "CASH_OUT",
            "DEBIT",
            "PAYMENT",
            "TRANSFER"
        ]
    )


with col2:

    receiver = st.text_input(
        "Receiver Account ID",
        placeholder="Enter receiver account ID"
    )

    hour = st.number_input(
        "Transaction Hour",
        min_value=0,
        max_value=23,
        value=12,
        step=1
    )


# ==========================================
# 6. PREDICTION
# ==========================================

if st.button("Analyze Transaction", width="stretch"):

    if not sender.strip() or not receiver.strip():

        st.error(
            "Please enter both sender and receiver account IDs."
        )

    elif amount <= 0:

        st.error(
            "Please enter an amount greater than zero."
        )

    else:

        try:

            probability, alert = predict_transaction(
                sender,
                receiver,
                amount,
                transaction_type,
                hour
            )

            probability = float(probability)

            alert = str(alert).upper()

            st.session_state.history.append({

                "Sender": sender.strip(),

                "Receiver": receiver.strip(),

                "Amount (₹)": amount,

                "Type": transaction_type,

                "Hour": hour,

                "Fraud Probability": round(
                    probability * 100, 2
                ),

                "Alert": alert

            })

            st.success(
                "Transaction analyzed successfully!"
            )

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

            with result_col2:

                st.metric(
                    "Alert Status",
                    alert
                )

            if alert == "NORMAL":

                st.success(
                    "✅ Transaction appears normal."
                )

            elif alert == "RISK":

                st.warning(
                    "⚠️ Transaction requires further review."
                )

            elif alert == "FRAUD":

                st.error(
                    "🚨 High fraud risk detected!"
                )

            else:

                st.info(
                    f"Model alert: {alert}"
                )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )


st.divider()


# ==========================================
# 7. TRANSACTION ANALYTICS
# ==========================================

st.subheader("📊 Transaction Analytics")

history = st.session_state.history

total = len(history)

normal_count = sum(
    item["Alert"] == "NORMAL"
    for item in history
)

risk_count = sum(
    item["Alert"] == "RISK"
    for item in history
)

fraud_count = sum(
    item["Alert"] == "FRAUD"
    for item in history
)


# ==========================================
# 8. ANALYTICS METRICS
# ==========================================

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Total Analyzed",
        total
    )

with c2:

    st.metric(
        "Normal",
        normal_count
    )

with c3:

    st.metric(
        "Risk",
        risk_count
    )

with c4:

    st.metric(
        "Fraud",
        fraud_count
    )


# ==========================================
# 9. ALERT DISTRIBUTION PIE CHART
# ==========================================

st.subheader("📈 Alert Distribution")

if total > 0:

    chart_data = pd.DataFrame({

        "Alert": [
            "NORMAL",
            "RISK",
            "FRAUD"
        ],

        "Count": [
            normal_count,
            risk_count,
            fraud_count
        ]

    })

    fig = px.pie(

        chart_data,

        names="Alert",

        values="Count",

        color="Alert",

        color_discrete_map={

            "NORMAL": "#22c55e",

            "RISK": "#f59e0b",

            "FRAUD": "#ef4444"

        },

        hole=0.4

    )

    fig.update_traces(

        textinfo="label+percent",

        textfont_size=16,

        textfont_color="white"

    )

    fig.update_layout(

        title={

            "text": "Transaction Alert Distribution",

            "font": {
                "size": 22,
                "color": "white"
            },

            "x": 0.5

        },

        template="plotly_dark",

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font={
            "color": "white",
            "size": 14
        },

        legend={

            "title": "Alert Type",

            "font": {
                "color": "white",
                "size": 13
            },

            "orientation": "h",

            "y": -0.1,

            "x": 0.5,

            "xanchor": "center"

        },

        height=450,

        showlegend=True,

        margin=dict(
            t=70,
            b=70,
            l=20,
            r=20
        )

    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="alert_distribution_chart"
    )

else:

    st.info(
        "Analyze transactions to display the chart."
    )


# ==========================================
# 10. TRANSACTION HISTORY
# ==========================================

st.divider()

st.subheader("📋 Transaction History")

if total > 0:

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        width="stretch",
        hide_index=True
    )

    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="📥 Download Transaction History",

        data=csv,

        file_name="fraudshield_transaction_history.csv",

        mime="text/csv"

    )

else:

    st.info(
        "No transactions analyzed yet."
    )


# ==========================================
# 11. GNN MODEL PERFORMANCE
# ==========================================

st.divider()

st.subheader("🎯 GNN Model Performance")

st.caption(
    "Evaluation results from the held-out test dataset"
)


# ==========================================
# PERFORMANCE METRICS
# ==========================================

m1, m2, m3, m4, m5 = st.columns(5)

with m1:

    st.metric(
        "Accuracy",
        "82.0%"
    )

with m2:

    st.metric(
        "Precision",
        "70.0%"
    )

with m3:

    st.metric(
        "Recall",
        "67.3%"
    )

with m4:

    st.metric(
        "F1-Score",
        "68.6%"
    )

with m5:

    st.metric(
        "ROC-AUC",
        "83.52%"
    )


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

st.subheader("📊 Confusion Matrix")

confusion_data = pd.DataFrame(

    [
        [[2625, 375],
        [352, 880]]
    ],

    index=[
        "Actual Normal",
        "Actual Fraud"
    ],

    columns=[
        "Predicted Normal",
        "Predicted Fraud"
    ]

)

fig_cm = px.imshow(

    confusion_data,

    text_auto=True,

    labels={

        "x": "Predicted Label",

        "y": "Actual Label",

        "color": "Transactions"

    },

    title="GNN Confusion Matrix",

    color_continuous_scale="Blues"

)

fig_cm.update_layout(
    title={
        "text": "GNN Confusion Matrix",
        "font": {
            "color": "#38bdf8",
            "size": 22
        },
        "x": 0.5
    },

    xaxis={
        "title": {
            "text": "Predicted Label",
            "font": {"color": "#cbd9db", "size": 15}
        },
        "tickfont": {"color": "white"}
    },

    yaxis={
        "title": {
            "text": "Actual Label",
            "font": {"color": "#bfd4dd", "size": 15}
        },
        "tickfont": {"color": "white"}
    },

    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font={"color": "white"},
    height=400
)

st.plotly_chart(

    fig_cm,

    width="stretch",

    key="gnn_confusion_matrix"

)


# ==========================================
# 13. MODEL INFORMATION
# ==========================================

st.subheader("ℹ️ Model Information")

info_col1, info_col2 = st.columns(2)

with info_col1:

    st.markdown("""
    **Algorithm:** Graph Convolutional Network (GCN)

    **Framework:** PyTorch Geometric

    **Dataset:** PaySim Financial Transactions

    **Graph Structure:** Directed Transaction Graph

    **Prediction:** Transaction-level fraud classification
    """)

with info_col2:

    st.markdown(f"""
    **NORMAL Threshold:** Below {NORMAL_THRESHOLD * 100:.2f}%

    **RISK Range:** {NORMAL_THRESHOLD * 100:.2f}% to below {FRAUD_THRESHOLD * 100:.2f}%

    **FRAUD Threshold:** {FRAUD_THRESHOLD * 100:.2f}% and above

    **Device:** CPU

    **Model:** GNN-Based Fraud Detection
    """)

st.markdown("""
<div style="
    background-color: #12243a;
    color: #38bdf8;
    padding: 18px;
    border-radius: 10px;
    border-left: 5px solid #0ea5e9;
    font-size: 14px;
    line-height: 1.7;
">
    <b>ℹ️ Important Information</b><br><br>
    The performance metrics are from the held-out test dataset.
    The dashboard transaction counts represent only transactions
    analyzed in the current Streamlit session. The model is an
    academic prototype and supports accounts already present
    in its training graph.
</div>
""", unsafe_allow_html=True)


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "FraudShield AI | GNN-Based Financial Fraud Detection | "
    "Academic Project"
)
