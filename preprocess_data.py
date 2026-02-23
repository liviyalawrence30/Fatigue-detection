import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def preprocess_datasets():
    print("Starting Data Preprocessing...")
    
    # --- 1. Load Data ---
    try:
        wearables = pd.read_csv('wearables_data.csv')
        eeg = pd.read_csv('eeg_data.csv')
        print("Datasets loaded successfully.")
    except FileNotFoundError:
        print("Error: Input files not found. Run generation script first.")
        return

    # --- 2. Wearables Preprocessing ---
    print("\nProcessing Wearables Data...")
    
    # A. Outlier Handling (Physiological Clipping)
    # Real-world sensors often have spikes. We clip to safe physiological limits.
    # Heart Rate: <40 or >180 is likely error or extreme condition not relevant here (rest/fatigue)
    wearables['heart_rate'] = wearables['heart_rate'].clip(lower=40, upper=140)
    
    # EDA: Skin conductance is usually 0.01 - 20+ uS. Negative is impossible.
    wearables['eda_scl_usiemens'] = wearables['eda_scl_usiemens'].clip(lower=0.01, upper=40.0)
    
    # B. Scaling
    # Continuous vars -> Standard Scaling (Z-score normalization)
    scaler_standard = StandardScaler()
    cols_continuous = ['eda_scl_usiemens', 'heart_rate']
    wearables[cols_continuous] = scaler_standard.fit_transform(wearables[cols_continuous])
    
    # Ordinal/Index vars -> MinMax Scaling (0-1)
    # This preserves the rank but normalized the magnitude differences
    scaler_minmax = MinMaxScaler()
    cols_ordinal = ['IndexRiskR', 'IndexRiskL', 'Borg Test']
    wearables[cols_ordinal] = scaler_minmax.fit_transform(wearables[cols_ordinal])
    
    print(f"Wearables processed. Shape: {wearables.shape}")
    
    # --- 3. EEG Preprocessing ---
    print("\nProcessing EEG Data...")
    
    # EEG Ratios are already 0-1 (roughly), but their distributions can be skewed.
    # Standard scaling helps many classifiers (SVM, Neural Nets).
    scaler_eeg = StandardScaler()
    eeg_cols = ['theta_ratio', 'beta_ratio', 'gamma_ratio', 'alpha_ratio']
    eeg[eeg_cols] = scaler_eeg.fit_transform(eeg[eeg_cols])
    
    print(f"EEG processed. Shape: {eeg.shape}")
    
    # --- 4. Save Processed Data ---
    wearables.to_csv('wearables_processed.csv', index=False)
    eeg.to_csv('eeg_processed.csv', index=False)
    
    print("\nSuccess! Saved to:")
    print(" - wearables_processed.csv")
    print(" - eeg_processed.csv")

if __name__ == "__main__":
    preprocess_datasets()
