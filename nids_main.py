import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(page_title="AI NIDS Dashboard", layout="wide")
st.title("AI-Based Network Intrusion Detection System")

st.markdown("""
###Project Overview
This system uses Machine Learning (**Random Forest Algorithm**) to analyze network traffic.
It classifies traffic into:
- **Benign** (Safe)
- **Malicious** (Cyber Attacks) 

### Modes
- **Simulation Mode**
- **Production Mode (CIC)**: Train on CIC-IDS2017 CSV
""")

# -------------------------------------------------
# SIDEBAR CONFIGURATION
# -------------------------------------------------
st.sidebar.header("Configuration")

data_mode = st.sidebar.selectbox(
    "Select Data Mode",
    ["Simulation Mode", "Production Mode (CIC-IDS2017 CSV)"]
)

n_estimators = st.sidebar.slider(
    "Number of Trees (Random Forest)", 10, 200, 100
)

train_size = st.sidebar.slider(
    "Training Data Size (%)", 50, 90, 80
)

# -------------------------------------------------
# RESET SESSION STATE ON MODE CHANGE
# -------------------------------------------------
if "last_mode" not in st.session_state:
    st.session_state["last_mode"] = data_mode

if st.session_state["last_mode"] != data_mode:
    st.session_state.clear()
    st.session_state["last_mode"] = data_mode

# -------------------------------------------------
# DATA LOADING
# -------------------------------------------------
@st.cache_data
def load_data(mode):
    if mode == "Production Mode (CIC-IDS2017 CSV)":
        df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

        # Clean column names
        df.columns = df.columns.str.strip()

        # Convert labels to binary
        df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

        # Keep only numeric features
        df = df.select_dtypes(include=[np.number])

        # Handle inf / NaN (MANDATORY for CIC)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        return df

    # ---------- SIMULATION MODE ----------
    np.random.seed(42)
    n = 5000

    df = pd.DataFrame({
        "Destination_Port": np.random.randint(1, 65535, n),
        "Flow_Duration": np.random.randint(100, 100000, n),
        "Total_Fwd_Packets": np.random.randint(1, 100, n),
        "Packet_Length_Mean": np.random.uniform(10, 1500, n),
        "Active_Mean": np.random.uniform(0, 1000, n),
        "Label": np.random.choice([0, 1], size=n, p=[0.7, 0.3])
    })

    return df


df = load_data(data_mode)

# -------------------------------------------------
# PREPROCESSING
# -------------------------------------------------
X = df.drop("Label", axis=1)
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=(100 - train_size) / 100,
    random_state=42
)

# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------
st.divider()
st.subheader("1. Model Training")

if st.button("Train Model Now"):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )
    model.fit(X_train, y_train)

    st.session_state["model"] = model
    st.session_state["features"] = X_train.columns.tolist()

    st.success("Model trained successfully")

# -------------------------------------------------
# PERFORMANCE METRICS
# -------------------------------------------------
st.subheader("2. Performance Metrics")

if "model" in st.session_state:
    model = st.session_state["model"]
    feats = st.session_state["features"]

    y_pred = model.predict(X_test[feats])
    acc = accuracy_score(y_test, y_pred)

    st.metric("Accuracy", f"{acc*100:.2f}%")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax)
    st.pyplot(fig)
else:
    st.warning("Train the model first")

# -------------------------------------------------
# LIVE SIMULATION
# -------------------------------------------------
st.divider()
st.subheader("3. Live Traffic Simulation")

# ---------- SIMULATION MODE ----------
if data_mode == "Simulation Mode":
    st.write("Manual packet-parameter simulation")

    c1, c2, c3, c4 = st.columns(4)

    flow = c1.number_input("Flow Duration", 0, 100000, 500)
    pkts = c2.number_input("Total Packets", 0, 500, 100)
    plen = c3.number_input("Packet Length Mean", 0, 1500, 500)
    active = c4.number_input("Active Mean", 0, 1000, 50)

    if st.button("Analyze Packet"):
        if "model" in st.session_state:
            sample = np.array([[80, flow, pkts, plen, active]])
            pred = st.session_state["model"].predict(sample)
            st.success("BENIGN" if pred[0] == 0 else "MALICIOUS")
        else:
            st.error("Train the model first")

# ---------- PRODUCTION MODE ----------
else:
    st.write("Manual packet-parameter simulation (Approximate)")

    st.warning(
        "⚠️ This simulator approximates CIC features using a benign baseline. "
        "It is for demonstration only."
    )

    if "model" in st.session_state:
        c1, c2, c3, c4 = st.columns(4)

        flow = c1.number_input("Flow Duration", 0, 100000, 500)
        pkts = c2.number_input("Total Packets", 0, 5000, 100)
        plen = c3.number_input("Packet Length Mean", 0, 1500, 500)
        active = c4.number_input("Active Mean", 0, 1000, 50)

        if st.button("Analyze Traffic"):
            # ✅ BENIGN-ONLY BASELINE
            base = X_train[y_train == 0].median().to_dict()

            mapping = {
                "Flow Duration": flow,
                "Total Fwd Packets": pkts,
                "Packet Length Mean": plen,
                "Active Mean": active,
                "Flow Packets/s": pkts / max(flow, 1),
                "Flow Bytes/s": (pkts * plen) / max(flow, 1)
            }

            for k, v in mapping.items():
                if k in base:
                    base[k] = v

            X_live = pd.DataFrame([base])
            pred = st.session_state["model"].predict(X_live)

            st.success("BENIGN" if pred[0] == 0 else "MALICIOUS")
