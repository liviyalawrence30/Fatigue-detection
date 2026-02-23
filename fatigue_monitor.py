import pandas as pd
import numpy as np
import time
import sys
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ANSI Colors for Console Output
RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
RESET = "\033[0m"

def load_and_train():
    print("Loading processed data...")
    try:
        eeg = pd.read_csv('eeg_processed.csv')
        wearables = pd.read_csv('wearables_processed.csv')
    except FileNotFoundError:
        print("Error: Processed data files not found. Run preprocess_data.py first.")
        sys.exit(1)

    # Combine datasets for training
    # Assuming they are row-aligned (generated together)
    # We drop one of the 'fatigue_level' columns
    X_eeg = eeg.drop('fatigue_level', axis=1)
    X_wear = wearables.drop('fatigue_level', axis=1)
    y = wearables['fatigue_level']
    
    X = pd.concat([X_eeg, X_wear], axis=1)
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    
    print(f"Training Fatigue Model on {len(X_train)} samples...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    print("Model Trained.")
    
    return clf, X_test, y_test

def monitor_fatigue(clf, X_test, y_test):
    print("\nStarting Real-time Fatigue Monitoring Simulation...")
    print("Press Ctrl+C to stop.\n")
    
    time.sleep(1)
    
    # Simulate data stream
    for i in range(len(X_test)):
        sample = X_test.iloc[[i]]
        true_label = y_test.iloc[i]
        
        # Get Probability of Fatigue (Class 1)
        prob_fatigue = clf.predict_proba(sample)[0][1]
        
        # Get Risk Index (Normalized) for logic check
        # Column name might vary, ensuring we get the valid column
        risk_index = sample['IndexRiskR'].values[0] if 'IndexRiskR' in sample.columns else 0
        
        # --- ALERT LOGIC ---
        status = f"{GREEN}Normal{RESET}"
        
        if prob_fatigue > 0.5:
            # It's fatigue, but how bad?
            
            # SEVERE Condition for Alert
            if prob_fatigue > 0.90 or risk_index > 0.8:
                status = f"{RED}!!! SEVERE FATIGUE DETECTED !!!{RESET}"
                details = f"Fatigue Prob: {prob_fatigue:.2f} | Risk: {risk_index:.2f}"
                print(f"[{i}] Status: {status} \t {details}")
                
            # HIGH Condition for Alert
            elif prob_fatigue > 0.75:
                status = f"{YELLOW}HIGH FATIGUE WARNING{RESET}"
                print(f"[{i}] Status: {status} \t\t Fatigue Prob: {prob_fatigue:.2f}")
            
            # Moderate/Low Fatigue
            else:
                # Optional: Don't spam console for low level detected fatigue, or print as info
                pass # keeping console clean for alerts
        
        # Simulate time delay (fast forward for demo)
        time.sleep(0.05) 

if __name__ == "__main__":
    model, X_stream, y_stream = load_and_train()
    try:
        monitor_fatigue(model, X_stream, y_stream)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
