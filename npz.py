import numpy as np
import os
from scipy.signal import butter, filtfilt, savgol_filter, medfilt

# ============================================
# PATH SETUP (FIXED)
# ============================================
base_dir = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(base_dir, "Drowsy Datasets")

print("Data folder path:", data_folder)
print("Exists:", os.path.exists(data_folder))

if not os.path.exists(data_folder):
    raise FileNotFoundError("❌ ecg_data folder not found!")

files = sorted([f for f in os.listdir(data_folder) if f.endswith(".csv")])
print("Found files:", files)

# ============================================
# PARAMETERS
# ============================================
fs = 200

WINDOW_SEC = 20
OVERLAP_SEC = 10

window_size = fs * WINDOW_SEC
step_size = fs * (WINDOW_SEC - OVERLAP_SEC)

# ============================================
# FILTER DESIGN (0.5–40 Hz)
# ============================================
lowcut = 0.5
highcut = 40

b, a = butter(4, [lowcut/(fs/2), highcut/(fs/2)], btype='band')

# ============================================
# STORAGE
# ============================================
all_segments = []
all_labels = []

# ============================================
# PROCESS FILES
# ============================================
for file in files:

    print("\nProcessing:", file)

    file_path = os.path.join(data_folder, file)

    try:
        ecg = np.loadtxt(file_path)
    except:
        print("❌ Error reading:", file)
        continue

    if len(ecg) < window_size:
        print("⚠️ Too short → skipped")
        continue

    # ----------------------------------------
    # STEP 1: REMOVE DC OFFSET
    # ----------------------------------------
    ecg = ecg - np.mean(ecg)

    # ----------------------------------------
    # STEP 2: BANDPASS FILTER
    # ----------------------------------------
    ecg_filtered = filtfilt(b, a, ecg)

    # ----------------------------------------
    # STEP 3: MEDIAN FILTER (REMOVE SPIKES)
    # ----------------------------------------
    ecg_filtered = medfilt(ecg_filtered, kernel_size=5)

    # ----------------------------------------
    # STEP 4: SMOOTHING
    # ----------------------------------------
    ecg_clean = savgol_filter(ecg_filtered, 11, 3)

    # ----------------------------------------
    # STEP 5: ROBUST NORMALIZATION (BEST)
    # ----------------------------------------
    median = np.median(ecg_clean)
    mad = np.median(np.abs(ecg_clean - median)) + 1e-8

    ecg_clean = (ecg_clean - median) / mad

    # ----------------------------------------
    # STEP 6: FINAL CLIP (SAFE RANGE)
    # ----------------------------------------
    ecg_clean = np.clip(ecg_clean, -3, 3)

    # ----------------------------------------
    # SEGMENTATION
    # ----------------------------------------
    count = 0

    for start in range(0, len(ecg_clean) - window_size + 1, step_size):

        segment = ecg_clean[start:start + window_size]

        if len(segment) == window_size:
            all_segments.append(segment)
            all_labels.append(0)  # placeholder
            count += 1

    print(f"✅ Segments extracted: {count}")

# ============================================
# FINAL DATASET
# ============================================
X = np.array(all_segments)
y = np.array(all_labels)

print("\n==========================")
print("FINAL DATASET")
print("==========================")
print("X shape:", X.shape)
print("y shape:", y.shape)

# ============================================
# SAVE NPZ
# ============================================
save_path = os.path.join(base_dir, "drowsy.npz")
np.savez(save_path, X=X, y=y)

print("\n🎉 CLEAN NPZ CREATED →", save_path)