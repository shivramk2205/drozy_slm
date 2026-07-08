import numpy as np
import pandas as pd

from scipy.signal import find_peaks, welch
from scipy.integrate import trapezoid

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt
import requests

# ============================================
# LOAD DATA
# ============================================
data = np.load("drozy_dataset.npz")
X = data["X"]

print("Loaded ECG:", X.shape)

# ============================================
# R-PEAK DETECTION
# ============================================
def detect_r_peaks(ecg, fs=512):
    ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)
    peaks, _ = find_peaks(ecg, distance=int(0.4 * fs), height=0.5)
    return peaks

def compute_rr(peaks, fs=512):
    return np.diff(peaks) / fs

# ============================================
# FEATURE EXTRACTION
# ============================================
def extract_features(signal):

    ecg = signal.squeeze()
    peaks = detect_r_peaks(ecg)

    if len(peaks) < 5:
        return None

    rr = compute_rr(peaks)
    if len(rr) < 5:
        return None

    rr_mean = np.mean(rr)
    hr_mean = 60 / (rr_mean + 1e-8)
    sdnn = np.std(rr)

    diff_rr = np.diff(rr)
    rmssd = np.sqrt(np.mean(diff_rr**2))

    nn50 = np.sum(np.abs(diff_rr) > 0.05)
    pnn50 = (nn50 / len(diff_rr)) * 100
    sdsd = np.std(diff_rr)
    hr_var = np.var(60 / rr)

    fs_rr = 4
    t_rr = np.cumsum(rr)
    t_rr = np.insert(t_rr, 0, 0)

    t_interp = np.arange(0, t_rr[-1], 1/fs_rr)
    rr_interp = np.interp(t_interp, t_rr[:-1], rr)

    f, psd = welch(rr_interp, fs=fs_rr, nperseg=min(256, len(rr_interp)))

    lf = trapezoid(psd[(f >= 0.04) & (f < 0.15)])
    hf = trapezoid(psd[(f >= 0.15) & (f < 0.40)])

    total = lf + hf

    lf_hf = lf / (hf + 1e-6)
    lfnu = lf / (total + 1e-6)
    hfnu = hf / (total + 1e-6)

    return [
        rr_mean, hr_mean, sdnn, rmssd,
        nn50, pnn50, sdsd, hr_var,
        lf, hf, total, lf_hf, lfnu, hfnu
    ]

# ============================================
# BUILD FEATURES
# ============================================
features = []

for i in range(len(X)):
    feat = extract_features(X[i])
    if feat is not None:
        features.append(feat)

X_feat = np.array(features)
print("Feature shape:", X_feat.shape)

# ============================================
# FATIGUE INDEX (ADVANCED PVT)
# ============================================
def fatigue_index(f):
    rmssd, sdnn, hr, lf_hf = f[3], f[2], f[1], f[11]

    return (
        0.35*(rmssd/0.1) +
        0.25*(sdnn/0.15) -
        0.20*(hr/100) +
        0.20*(1/(lf_hf/3 + 1e-6))
    )

FI = np.array([fatigue_index(f) for f in X_feat])
threshold = np.percentile(FI, 65)
y = (FI > threshold).astype(int)

# ============================================
# SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X_feat, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================
# SCALING
# ============================================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ============================================
# SVM + KNN
# ============================================
svm = SVC(kernel='rbf', probability=True)
knn = KNeighborsClassifier(n_neighbors=5)

svm.fit(X_train_s, y_train)
knn.fit(X_train_s, y_train)

svm_pred = svm.predict(X_test_s)
knn_pred = knn.predict(X_test_s)

# ============================================
# CNN MODEL
# ============================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.fc = nn.Linear(32*2560, 2)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# prepare CNN input
X_cnn = torch.tensor(X[:len(y)], dtype=torch.float32).unsqueeze(1)
y_t = torch.tensor(y, dtype=torch.long)

train_ds = TensorDataset(X_cnn, y_t)
loader = DataLoader(train_ds, batch_size=32, shuffle=True)

model = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\nTraining CNN...")
for epoch in range(5):
    for xb, yb in loader:
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

# evaluate CNN
with torch.no_grad():
    out = model(X_cnn)
    cnn_pred = torch.argmax(out, dim=1).numpy()

# ============================================
# COMPARISON
# ============================================
print("\n--- MODEL COMPARISON ---")

print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
print("KNN Accuracy:", accuracy_score(y_test, knn_pred))
print("CNN Accuracy:", accuracy_score(y, cnn_pred))

# ============================================
# REASONING
# ============================================
def reasoning(feat):
    rmssd, hr, lf_hf = feat[3], feat[1], feat[11]

    if rmssd > 0.06:
        s = "high HRV → drowsy"
    else:
        s = "low HRV → alert"

    if lf_hf < 1:
        b = "parasympathetic"
    else:
        b = "sympathetic"

    return s, b

status, balance = reasoning(X_feat[0])

# ============================================
# LLM EXPLANATION
# ============================================
def explain(pred, model_name):

    label = "Drowsy" if pred == 1 else "Alert"

    prompt = f"""
Model: {model_name}
Prediction: {label}

HRV Status: {status}
Autonomic: {balance}

Explain why this prediction is made.
"""

    try:
        res = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "mistral", "prompt": prompt, "stream": False}
        )
        return res.json()["response"]
    except:
        return "LLM failed"

print("\n--- SAMPLE EXPLANATION ---")
print(explain(svm_pred[0], "SVM"))