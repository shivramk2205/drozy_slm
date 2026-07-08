import numpy as np
import pandas as pd

from scipy.signal import find_peaks, welch
from scipy.integrate import trapezoid

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score

import matplotlib.pyplot as plt
import requests

# ============================================
# LOAD NPZ DATA
# ============================================
data = np.load("drowsy.npz")
X = data["X"]

print("Loaded ECG:", X.shape)

# ============================================
# R-PEAK DETECTION
# ============================================
def detect_r_peaks(ecg, fs=512):
    ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)

    peaks, _ = find_peaks(
        ecg,
        distance=int(0.4 * fs),
        height=0.5
    )
    return peaks

def compute_rr(peaks, fs=512):
    return np.diff(peaks) / fs

# ============================================
# FEATURE EXTRACTION (HRV)
# ============================================
def extract_features(signal):

    ecg = signal.squeeze()
    peaks = detect_r_peaks(ecg)

    if len(peaks) < 5:
        return None

    rr = compute_rr(peaks)
    if len(rr) < 5:
        return None

    # ---- Time domain ----
    rr_mean = np.mean(rr)
    hr_mean = 60 / (rr_mean + 1e-8)
    sdnn = np.std(rr)

    diff_rr = np.diff(rr)
    rmssd = np.sqrt(np.mean(diff_rr**2))

    nn50 = np.sum(np.abs(diff_rr) > 0.05)
    pnn50 = (nn50 / len(diff_rr)) * 100
    sdsd = np.std(diff_rr)
    hr_var = np.var(60 / rr)

    # ---- Frequency domain ----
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
# BUILD FEATURE MATRIX
# ============================================
features = []

for i in range(len(X)):
    feat = extract_features(X[i])
    if feat is not None:
        features.append(feat)

X_feat = np.array(features)
print("Extracted features:", X_feat.shape)

# ============================================
# ADVANCED PVT (FATIGUE INDEX)
# ============================================
def compute_fatigue_index(feat):

    rr_mean, hr, sdnn, rmssd = feat[0], feat[1], feat[2], feat[3]
    lf_hf = feat[11]

    rmssd_n = rmssd / 0.1
    sdnn_n  = sdnn / 0.15
    hr_n    = hr / 100
    lf_hf_n = lf_hf / 3

    FI = (
        0.35 * rmssd_n +
        0.25 * sdnn_n -
        0.20 * hr_n +
        0.20 * (1 / (lf_hf_n + 1e-6))
    )

    return FI

FI_values = np.array([compute_fatigue_index(f) for f in X_feat])

# Adaptive threshold
threshold = np.percentile(FI_values, 65)
y = (FI_values > threshold).astype(int)

print("Fatigue threshold:", threshold)

# ============================================
# VISUALIZE FATIGUE DISTRIBUTION
# ============================================
plt.hist(FI_values, bins=30)
plt.axvline(threshold, color='r', linestyle='--')
plt.title("Fatigue Index Distribution")
plt.xlabel("Fatigue Index")
plt.ylabel("Count")
plt.show()

# ============================================
# TRAIN TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X_feat, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================
# SCALING
# ============================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================
# TRAIN MODELS
# ============================================
svm_model = SVC(kernel='rbf', probability=True)
knn_model = KNeighborsClassifier(n_neighbors=5)

print("\nTraining SVM...")
svm_model.fit(X_train, y_train)

print("Training KNN...")
knn_model.fit(X_train, y_train)

# ============================================
# EVALUATION
# ============================================
svm_preds = svm_model.predict(X_test)
knn_preds = knn_model.predict(X_test)

print("\n--- SVM Report ---")
print(classification_report(y_test, svm_preds))

print("\n--- KNN Report ---")
print(classification_report(y_test, knn_preds))

print("\nModel Comparison:")
print("SVM Accuracy:", accuracy_score(y_test, svm_preds))
print("KNN Accuracy:", accuracy_score(y_test, knn_preds))

# ============================================
# SAMPLE PREDICTION
# ============================================
sample = X_test[0].reshape(1, -1)

svm_pred = svm_model.predict(sample)[0]
svm_prob = svm_model.predict_proba(sample).max()

# ============================================
# REASONING
# ============================================
def reasoning_logic(feat):

    rmssd = feat[3]
    hr = feat[1]
    lf_hf = feat[11]

    if rmssd > 0.06 and hr < 70:
        status = "high HRV and low heart rate indicating drowsiness"
    elif rmssd < 0.03:
        status = "low HRV indicating alert/stress"
    else:
        status = "moderate HRV"

    if lf_hf > 2:
        balance = "sympathetic dominance"
    elif lf_hf < 1:
        balance = "parasympathetic dominance"
    else:
        balance = "balanced autonomic activity"

    return status, balance

status, balance = reasoning_logic(X_feat[0])

# ============================================
# LLM EXPLANATION (MISTRAL)
# ============================================
def explain(pred, prob, status, balance, model_name):

    label = "Drowsy" if pred == 1 else "Alert"

    prompt = f"""
You are an expert in ECG-based fatigue detection.

Model used: {model_name}

Prediction: {label}
Confidence: {prob:.2f}

Physiological interpretation:
- {status}
- Autonomic balance: {balance}

Explain clearly why this prediction was made using HRV concepts.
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
        return f"LLM failed: {e}"

# ============================================
# FINAL OUTPUT
# ============================================
print("\n--- FINAL OUTPUT ---")
print("Prediction:", "Drowsy" if svm_pred else "Alert")
print("Confidence:", svm_prob)
print("Reasoning:", status, "|", balance)

print("\nLLM Explanation:\n")
print(explain(svm_pred, svm_prob, status, balance, "SVM"))