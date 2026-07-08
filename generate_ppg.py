import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt

# Configuration
FS = 200
BASE_DIR = "/Users/shivram/drozy_slm"
ECG_ALERT_DIR = os.path.join(BASE_DIR, "ecg_data")
ECG_DROWSY_DIR = os.path.join(BASE_DIR, "Drowsy Datasets")
PPG_ALERT_DIR = os.path.join(BASE_DIR, "ppg_alert_data")
PPG_DROWSY_DIR = os.path.join(BASE_DIR, "ppg_drowsy_data")

# Create output directories
os.makedirs(PPG_ALERT_DIR, exist_ok=True)
os.makedirs(PPG_DROWSY_DIR, exist_ok=True)

# Bandpass filter for ECG to accurately detect R-peaks
def get_r_peaks(ecg_raw):
    # Filter constraints identical to processing plan
    b, a = butter(4, [0.5 / (FS / 2), 40 / (FS / 2)], btype='band')
    # Use padding to prevent filtering edge effects, but signal might be short, so watch out
    try:
        ecg_filt = filtfilt(b, a, ecg_raw)
    except Exception:
        ecg_filt = ecg_raw - np.mean(ecg_raw)
    
    ecg_norm = (ecg_filt - np.mean(ecg_filt)) / (np.std(ecg_filt) + 1e-8)
    peaks, _ = find_peaks(ecg_norm, distance=int(0.4 * FS), height=0.5)
    return peaks, ecg_norm

# Generate a single normalized PPG pulse
def get_ppg_pulse_template():
    # Length of a single pulse response (0.8 seconds to naturally decay)
    length = int(0.8 * FS)
    t = np.linspace(0, 0.8, length)
    
    # Systolic component (Primary fast wave)
    v_sys = 1.0 * np.exp(-((t - 0.1) ** 2) / (2 * 0.05**2))
    
    # Diastolic component (Secondary slower wave)
    v_dia = 0.4 * np.exp(-((t - 0.35) ** 2) / (2 * 0.08**2))
    
    pulse = v_sys + v_dia
    return pulse

# Core generator
def synthesize_ppg(ecg_raw, state="alert"):
    peaks, ecg_norm = get_r_peaks(ecg_raw)
    
    # Initialize blank PPG array
    ppg = np.zeros_like(ecg_raw)
    pulse = get_ppg_pulse_template()
    pulse_length = len(pulse)
    
    # Pulse Transit Time ~ 250ms (50 samples delay from R-peak)
    ptt = int(0.25 * FS)
    
    for r in peaks:
        start_idx = r + ptt
        end_idx = start_idx + pulse_length
        if end_idx < len(ppg):
            ppg[start_idx:end_idx] += pulse
        elif start_idx < len(ppg):
            # Truncated pulse at the end
            rem = len(ppg) - start_idx
            ppg[start_idx:] += pulse[:rem]
            
    # Add Respiration / Baseline Wander (Physiological Noise)
    t = np.arange(len(ppg)) / FS
    resp_rate = 0.25 if state == "alert" else 0.15  # slower breathing when drowsy
    wander1 = 0.2 * np.sin(2 * np.pi * resp_rate * t) 
    wander2 = 0.1 * np.sin(2 * np.pi * (resp_rate/2.0) * t + 0.5)
    
    # High-frequency sensor noise
    sensor_noise = np.random.normal(0, 0.015, len(ppg))
    
    final_ppg = ppg + wander1 + wander2 + sensor_noise
    return final_ppg, peaks, ecg_norm

def process_directory(input_dir, output_dir, state):
    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".csv")])
    for f in files:
        file_path = os.path.join(input_dir, f)
        try:
            ecg_raw = np.loadtxt(file_path)
        except Exception as e:
            print(f"Skipping {f} - couldn't load.")
            continue
            
        if len(ecg_raw) < FS:
            print(f"Skipping {f} - too short.")
            continue
            
        ppg_sync, _, _ = synthesize_ppg(ecg_raw, state)
        
        # Save exact exact same format (1 column per line)
        out_path = os.path.join(output_dir, f.replace("ecg_", "ppg_").replace("drowsy_", "ppg_drowsy_"))
        np.savetxt(out_path, ppg_sync, fmt="%.4f")
        print(f"Saved {out_path}")

if __name__ == "__main__":
    print("Generating Synthetic PPG for Alert Dataset...")
    process_directory(ECG_ALERT_DIR, PPG_ALERT_DIR, "alert")
    
    print("\nGenerating Synthetic PPG for Drowsy Dataset...")
    process_directory(ECG_DROWSY_DIR, PPG_DROWSY_DIR, "drowsy")
    
    print("\nGenerating Validation Plot...")
    # Load one file to plot
    sample_file = os.path.join(ECG_ALERT_DIR, "ecg_01.csv")
    ecg_raw = np.loadtxt(sample_file)
    ppg_sync, peaks, ecg_norm = synthesize_ppg(ecg_raw, "alert")
    
    plt.figure(figsize=(12, 5))
    t = np.arange(len(ecg_raw)) / FS
    
    # Plot only 10 seconds for clarity
    limit = 10 * FS
    plt.plot(t[:limit], ecg_norm[:limit], label="ECG (normalized)", alpha=0.7)
    plt.plot(t[:limit], ppg_sync[:limit], label="Synthetic PPG", color='red', linewidth=2)
    plt.scatter(t[peaks[peaks < limit]], ecg_norm[peaks[peaks < limit]], color='black', marker='x', label="Detected R-Peaks")
    
    plt.title("Synchronous Multimodal Data: ECG vs. Generated PPG (First 10s)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("/tmp/ppg_validation.png", dpi=150)
    print("\nSaved validation plot to /tmp/ppg_validation.png")
    print("Done!")
