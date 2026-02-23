import streamlit as st
import pandas as pd
import numpy as np
import time
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Fatigue Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }
    .severe-alert {
        background-color: #ffcccc;
        color: #990000;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 10px;
    }
    .high-alert {
        background-color: #fff4cc;
        color: #996600;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_and_prep_data():
    try:
        eeg = pd.read_csv('eeg_processed.csv')
        wearables = pd.read_csv('wearables_processed.csv')
    except FileNotFoundError:
        st.error("Data files not found. Please run preprocessing first.")
        return None, None, None

    X_eeg = eeg.drop('fatigue_level', axis=1)
    X_wear = wearables.drop('fatigue_level', axis=1)
    y = wearables['fatigue_level']
    
   
    X = pd.concat([X_eeg, X_wear], axis=1)

    
    try:
        raw_wearables = pd.read_csv('wearables_data.csv')
    except:
        raw_wearables = wearables # Fallback
        
    return X, y, raw_wearables

@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    return clf, X_test, y_test

# --- Sidebar ---
st.sidebar.title("Controls")
mode = st.sidebar.radio("Operation Mode", ["Simulation", "Manual Testing"])

if mode == "Simulation":
    start_btn = st.sidebar.button("Start/Resume Monitoring", type="primary")
    stop_btn = st.sidebar.button("Stop Monitoring")
    st.sidebar.markdown("---")
    speed = st.sidebar.slider("Simulation Speed (sec/sample)", 0.1, 2.0, 0.5)
else:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Manual Inputs")
    st.sidebar.markdown("**EEG Ratios**")
    theta = st.sidebar.slider("Theta Ratio", 0.0, 1.0, 0.2)
    beta = st.sidebar.slider("Beta Ratio", 0.0, 1.0, 0.4)
    gamma = st.sidebar.slider("Gamma Ratio", 0.0, 1.0, 0.1)
    alpha = st.sidebar.slider("Alpha Ratio", 0.0, 1.0, 0.3)
    
    st.sidebar.markdown("**Wearable Data**")
    hr = st.sidebar.slider("Heart Rate (BPM)", 40, 140, 75)
    eda = st.sidebar.slider("EDA (µS)", 0.0, 40.0, 5.0)
    risk_r = st.sidebar.slider("Risk Index R", 0.0, 10.0, 2.0)
    risk_l = st.sidebar.slider("Risk Index L", 0.0, 10.0, 2.0)
    borg = st.sidebar.slider("Borg Test Score", 6.0, 20.0, 10.0)

# --- Main Interface ---

st.title("🧠 Real-time Fatigue Detection System")
st.markdown("Monitoring EEG and Wearable Biosignals to detect driver fatigue levels.")

# Placeholders for Layout
alert_placeholder = st.empty()
metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
chart_placeholder = st.empty()

# Load Data
X, y, raw_data_display = load_and_prep_data()

if X is not None:
    clf, X_test, y_test = train_model(X, y)
    
    if mode == "Simulation":
        # Session State for Simulation
        if 'index' not in st.session_state:
            st.session_state.index = 0
        if 'history' not in st.session_state:
            st.session_state.history = pd.DataFrame(columns=['Time', 'Fatigue Probability'])
        if 'running' not in st.session_state:
            st.session_state.running = False

        if start_btn:
            st.session_state.running = True
        if stop_btn:
            st.session_state.running = False

        # Simulation Loop
        if st.session_state.running:
            
            # Get current sample index (cycling through test set)
            idx = st.session_state.index % len(X_test)
            
            # 1. Model Prediction
            sample_row = X_test.iloc[[idx]]
            prob_fatigue = clf.predict_proba(sample_row)[0][1]
            
            # 2. Get Raw Display Values
            original_idx = sample_row.index[0]
            raw_sample = raw_data_display.iloc[original_idx]
            
            hr_val = raw_sample['heart_rate']
            eda_val = raw_sample['eda_scl_usiemens']
            risk_val = raw_sample['IndexRiskR']
            borg_val = raw_sample['Borg Test']

            # 3. Alert Logic
            risk_index_normalized = risk_val / 10.0
            
            if prob_fatigue > 0.5:
                if prob_fatigue > 0.90 or risk_index_normalized > 0.8:
                     alert_placeholder.error(f"🚨 SEVERE FATIGUE DETECTED! (Prob: {prob_fatigue:.1%}, Risk: {risk_val:.1f})")
                elif prob_fatigue > 0.75:
                     alert_placeholder.warning(f"⚠️ HIGH FATIGUE WARNING (Prob: {prob_fatigue:.1%})")
                else:
                     alert_placeholder.info(f"Monitor Active: Drowsiness Detected ({prob_fatigue:.1%})")
            else:
                 alert_placeholder.success("✅ Status Normal: Driver Alert")

            # 4. Update Metrics
            with metrics_col1:
                st.metric("Heart Rate (BPM)", f"{hr_val:.0f}")
            with metrics_col2:
                st.metric("EDA (µS)", f"{eda_val:.2f}")
            with metrics_col3:
                st.metric("Risk Index", f"{risk_val:.2f}")
            with metrics_col4:
                st.metric("Fatigue Prob.", f"{prob_fatigue:.2f}")

            # 5. Update Chart
            new_row = pd.DataFrame({'Time': [st.session_state.index], 'Fatigue Probability': [prob_fatigue]})
            st.session_state.history = pd.concat([st.session_state.history, new_row], ignore_index=True)
            chart_data = st.session_state.history.tail(100)
            
            with chart_placeholder:
                c = alt.Chart(chart_data).mark_line().encode(
                    x='Time',
                    y=alt.Y('Fatigue Probability', scale=alt.Scale(domain=[0, 1])),
                    color=alt.value('#FF4B4B')
                ).properties(height=300)
                st.altair_chart(c, use_container_width=True)

            # Increment and Rerun
            st.session_state.index += 1
            time.sleep(speed)
            try:
                st.rerun()
            except AttributeError:
                st.experimental_rerun()
        else:
            st.info("Simulation Paused. Press 'Start/Resume' in the sidebar.")
            
    else:
        # --- Manual Testing Mode ---
        # Construct input vector matching the training features
        # Order: [theta_ratio, beta_ratio, gamma_ratio, alpha_ratio, eda_scl_usiemens, heart_rate, IndexRiskR, IndexRiskL, Borg Test]
        input_data = pd.DataFrame([{
            'theta_ratio': theta,
            'beta_ratio': beta,
            'gamma_ratio': gamma,
            'alpha_ratio': alpha,
            'eda_scl_usiemens': eda,
            'heart_rate': hr,
            'IndexRiskR': risk_r,
            'IndexRiskL': risk_l,
            'Borg Test': borg
        }])
        
        # Predict
        prob_fatigue = clf.predict_proba(input_data)[0][1]
        
        # Alert Logic
        risk_index_normalized = risk_r / 10.0
        if prob_fatigue > 0.5:
            if prob_fatigue > 0.90 or risk_index_normalized > 0.8:
                 alert_placeholder.error(f"🚨 SEVERE FATIGUE DETECTED! (Prob: {prob_fatigue:.1%}, Risk: {risk_r:.1f})")
            elif prob_fatigue > 0.75:
                 alert_placeholder.warning(f"⚠️ HIGH FATIGUE WARNING (Prob: {prob_fatigue:.1%})")
            else:
                 alert_placeholder.info(f"Manual Test: Drowsiness Detected ({prob_fatigue:.1%})")
        else:
             alert_placeholder.success("✅ Status Normal: Driver Alert")
             
        # Update Metrics
        with metrics_col1:
            st.metric("Heart Rate (BPM)", f"{hr:.0f}")
        with metrics_col2:
            st.metric("EDA (µS)", f"{eda:.2f}")
        with metrics_col3:
            st.metric("Risk Index", f"{risk_r:.2f}")
        with metrics_col4:
            st.metric("Fatigue Prob.", f"{prob_fatigue:.2f}")
            
        st.info("Adjust the sliders in the sidebar to test real-time predictions.")
