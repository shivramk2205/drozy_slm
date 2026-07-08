import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

# -------------------------
# Load Dataset
# -------------------------
data = np.load("drozy_dataset.npz")
X = data["X"]
y = data["y"]
print(data.files)
print("Loaded dataset:", X.shape)

# Per-segment normalization
X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# -------------------------
# DataLoader (VERY IMPORTANT)
# -------------------------
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# -------------------------
# Compute class weights
# -------------------------
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y),
    y=y
)

class_weights = torch.tensor(class_weights, dtype=torch.float32)
print("Class weights:", class_weights)

# -------------------------
# Improved CNN
# -------------------------
class TinyECGCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        # Attention layer
        self.attention = nn.Conv1d(64, 1, kernel_size=1)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 2)
        )

    def forward(self, x):

        x = self.conv(x)

        # Attention weights
        attention_weights = torch.softmax(self.attention(x), dim=2)

        # Apply attention
        x = x * attention_weights

        x = self.global_pool(x)

        x = self.fc(x)

        return x, attention_weights


model = TinyECGCNN()

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# -------------------------
# Training Loop
# -------------------------
print("\nTraining Stable SLM...")

for epoch in range(30):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        optimizer.zero_grad()
        outputs, _ = model(xb)
        loss = criterion(outputs, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch:02d}, Loss: {total_loss/len(train_loader):.4f}")

# -------------------------
# Evaluation
# -------------------------
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for xb, yb in test_loader:
        outputs, _ = model(xb)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.numpy())
        all_labels.extend(yb.numpy())

print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds))

from scipy.signal import find_peaks


def detect_r_peaks(ecg, fs=512):

    # normalize signal
    ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)

    # minimum distance between peaks (0.4 sec)
    min_distance = int(0.4 * fs)

    peaks, _ = find_peaks(
        ecg,
        distance=min_distance,
        height=0.5
    )

    return peaks

def compute_rr_intervals(peaks, fs=512):

    rr = np.diff(peaks) / fs

    return rr

from scipy.signal import find_peaks

import numpy as np
from scipy.signal import welch
import requests
from scipy.integrate import trapezoid

def extract_reasoning_features(signal, fs=512):

    ecg = signal.squeeze().numpy()

    # -----------------------------
    # Detect R peaks
    # -----------------------------
    peaks = detect_r_peaks(ecg, fs)

    if len(peaks) < 5:
        return {
            "hr_status": "insufficient ECG peaks detected",
            "autonomic_balance": "unknown",
            "rmssd": 0.0,
            "mean_hr": 0.0,
            "std_rr": 0.0,
            "lf_hf_ratio": 0.0
        }

    rr = compute_rr_intervals(peaks, fs)

    if len(rr) < 5:
        return {
            "hr_status": "insufficient RR intervals",
            "autonomic_balance": "unknown",
            "rmssd": 0.0,
            "mean_hr": 0.0,
            "std_rr": 0.0,
            "lf_hf_ratio": 0.0
        }

    # -----------------------------
    # TIME DOMAIN
    # -----------------------------
    rmssd = np.sqrt(np.mean(np.diff(rr)**2))

    mean_rr = np.mean(rr)
    mean_hr = 60 / (mean_rr + 1e-8)

    std_rr = np.std(rr)

    # -----------------------------
    # FREQUENCY DOMAIN
    # -----------------------------
    fs_rr = 4
    time_rr = np.cumsum(rr)
    time_rr = np.insert(time_rr, 0, 0)

    interp_time = np.arange(0, time_rr[-1], 1/fs_rr)
    rr_interp = np.interp(interp_time, time_rr[:-1], rr)

    f, psd = welch(rr_interp, fs=fs_rr, nperseg=min(256, len(rr_interp)))

    lf = trapezoid(psd[(f >= 0.04) & (f < 0.15)])
    hf = trapezoid(psd[(f >= 0.15) & (f < 0.4)])

    lf_hf_ratio = lf / (hf + 1e-6)

    # -----------------------------
    # IMPROVED INTERPRETATION
    # -----------------------------
    if rmssd < 0.03 and mean_hr > 80:
        hrv_status = "low HRV with high heart rate indicating stress or alert state"

    elif rmssd < 0.03:
        hrv_status = "reduced HRV indicating fatigue or stress"

    elif rmssd < 0.06:
        hrv_status = "moderate HRV indicating normal autonomic balance"

    else:
        hrv_status = "high HRV indicating parasympathetic dominance and possible drowsiness"

    # LF/HF interpretation
    if lf_hf_ratio > 2:
        balance = "sympathetic dominance (alert/stress)"
    elif lf_hf_ratio < 1:
        balance = "parasympathetic dominance (relaxed/drowsy)"
    else:
        balance = "balanced autonomic activity"

    # -----------------------------
    # FINAL OUTPUT
    # -----------------------------
    reasoning = {
        "hr_status": hrv_status,
        "autonomic_balance": balance,
        "rmssd": float(rmssd),
        "mean_hr": float(mean_hr),
        "std_rr": float(std_rr),
        "lf_hf_ratio": float(lf_hf_ratio)
    }

    return reasoning

import requests

def generate_explanation(pred, confidence, reasoning):

    label = "Drowsy" if pred == 1 else "Alert"

    prompt = f"""
You are an expert in ECG-based fatigue detection.

Model prediction: {label}
Confidence: {confidence:.2f}

Physiological features:
- HRV status: {reasoning['hr_status']}
- Autonomic balance: {reasoning['autonomic_balance']}
- RMSSD: {reasoning['rmssd']:.4f}
- Mean HR: {reasoning['mean_hr']:.2f} bpm
- LF/HF ratio: {reasoning['lf_hf_ratio']:.4f}

Explain:
1. Why this indicates drowsiness or alertness
2. How HRV relates to fatigue
3. Keep it simple and clear
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "prompt": prompt,
                "stream": False
            }
        )

        return response.json()["response"]

    except Exception as e:
        return f"Explanation failed: {e}"

import matplotlib.pyplot as plt
import numpy as np

def visualize_attention(ecg_signal, attention_weights):

    signal = ecg_signal.squeeze().numpy()
    attention = attention_weights.squeeze().detach().numpy()

    # Normalize attention
    attention = attention / np.max(attention)

    # Upsample attention to match ECG length
    attention_resized = np.interp(
    np.linspace(0, len(attention)-1, len(signal)),
    np.arange(len(attention)),
    attention
    )

    plt.figure(figsize=(14,4))

    # Plot ECG waveform
    plt.plot(signal, color="black", linewidth=1, label="ECG Signal")

    # Plot attention heatmap
    plt.scatter(
        range(len(signal)),
        signal,
        c=attention_resized,
        cmap="jet",
        s=6
    )

    plt.colorbar(label="Model Attention")

    plt.title("ECG Attention Heatmap (Explainable AI)")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")

    plt.show()

sample_logits, attention = model(X_test[:1])

probabilities = torch.softmax(sample_logits, dim=1)

prediction = torch.argmax(probabilities).item()
confidence = probabilities.max().item()

important_region = torch.argmax(attention).item()

print("Most influential ECG region index:", important_region)

# Visualize attention
visualize_attention(X_test[:1], attention)

reasoning = extract_reasoning_features(X_test[:1])
reasoning["attention_region"] = important_region

print("\n--- Explanation Layer Output ---")
print(generate_explanation(prediction, confidence, reasoning))