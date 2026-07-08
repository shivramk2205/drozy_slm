import os
import numpy as np
from preprocess import load_ecg, segment_signal

# -------------------------
# Load KSS labels
# -------------------------
def load_kss(file_path):
    kss_dict = {}
    with open(file_path, "r") as f:
        lines = f.readlines()
    
    for i, line in enumerate(lines):
        subject = i + 1
        values = list(map(int, line.strip().split()))
        kss_dict[subject] = values
    
    return kss_dict


# -------------------------
# Main dataset builder
# -------------------------
edf_folder = "DROZY/psg"
kss_file = "DROZY/KSS.txt"

kss_data = load_kss(kss_file)

X = []
y = []

for file in os.listdir(edf_folder):
    if file.endswith(".edf"):
        subject, session = file.replace(".edf", "").split("-")
        subject = int(subject)
        session = int(session) - 1  # zero index

        print(f"Processing {file}")

        # Load ECG
        signal, sfreq = load_ecg(os.path.join(edf_folder, file))
        segments = segment_signal(signal, sfreq)

        # Get KSS score
        kss_score = kss_data[subject][session]

        # Convert to binary label
        label = 1 if kss_score >= 5 else 0

        for seg in segments:
            X.append(seg)
            y.append(label)

X = np.array(X)
y = np.array(y)

print("\nFinal Dataset Shape:", X.shape)
print("Labels Distribution:", np.bincount(y))

np.savez("drozy_dataset.npz", X=X, y=y)
print("Dataset saved as drozy_dataset.npz")