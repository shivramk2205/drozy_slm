import numpy as np
from scipy.signal import find_peaks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


FS = 200
RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_npz_pair() -> tuple[np.ndarray, np.ndarray]:
    alert = np.load("finalalert.npz")
    drowsy = np.load("finaldrowsy.npz")

    X_alert, y_alert = alert["X"], alert["y"]
    X_drowsy, y_drowsy = drowsy["X"], drowsy["y"]

    X = np.concatenate([X_alert, X_drowsy], axis=0)  # (N, T, 2)
    y = np.concatenate([y_alert, y_drowsy], axis=0)  # (N,)
    return X.astype(np.float32), y.astype(np.int64)


def compute_hrv_like_features(ecg_segment: np.ndarray, fs: int = FS) -> list[float]:
    ecg = (ecg_segment - np.mean(ecg_segment)) / (np.std(ecg_segment) + 1e-8)
    peaks, _ = find_peaks(ecg, distance=int(0.4 * fs), height=0.5)

    if len(peaks) < 5:
        return [0.0] * 8

    rr = np.diff(peaks) / fs
    if len(rr) < 4:
        return [0.0] * 8

    diff_rr = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diff_rr**2))) if len(diff_rr) > 0 else 0.0
    rr_mean = float(np.mean(rr))
    hr_mean = float(60.0 / (rr_mean + 1e-8))
    sdnn = float(np.std(rr))
    nn50 = float(np.sum(np.abs(diff_rr) > 0.05))
    pnn50 = float((nn50 / max(1, len(diff_rr))) * 100.0)
    rr_min = float(np.min(rr))
    rr_max = float(np.max(rr))

    return [rr_mean, hr_mean, sdnn, rmssd, nn50, pnn50, rr_min, rr_max]


def extract_svm_features(X: np.ndarray) -> np.ndarray:
    feats = []
    for seg in X:
        ecg = seg[:, 0]
        ppg = seg[:, 1]

        # Statistical channel features
        stat = [
            float(np.mean(ecg)),
            float(np.std(ecg)),
            float(np.mean(np.abs(np.diff(ecg)))),
            float(np.mean(ppg)),
            float(np.std(ppg)),
            float(np.mean(np.abs(np.diff(ppg)))),
            float(np.corrcoef(ecg, ppg)[0, 1]),
        ]
        hrv = compute_hrv_like_features(ecg, fs=FS)
        feats.append(stat + hrv)
    return np.asarray(feats, dtype=np.float32)


class MultiModalCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_reasoning_text(segment: np.ndarray, pred_label: int, confidence: float) -> str:
    ecg = segment[:, 0]
    ppg = segment[:, 1]

    rr_mean, hr_mean, sdnn, rmssd, _, pnn50, _, _ = compute_hrv_like_features(ecg, fs=FS)
    ecg_var = float(np.std(ecg))
    ppg_var = float(np.std(ppg))
    coupling = float(np.corrcoef(ecg, ppg)[0, 1])
    if np.isnan(coupling):
        coupling = 0.0

    if pred_label == 0:
        state = "Alert"
        trend = (
            "Model sees relatively stable HRV/autonomic pattern and stronger multimodal consistency."
            if rmssd < 0.06 and hr_mean >= 60
            else "Model sees non-fatigue rhythm characteristics in this segment."
        )
    else:
        state = "Drowsy"
        trend = (
            "Model sees fatigue-like autonomic shift (higher variability/slower rhythm tendency)."
            if rmssd >= 0.06 or hr_mean < 60
            else "Model sees multimodal temporal pattern closer to drowsiness profile."
        )

    return (
        f"Prediction: {state} (confidence={confidence:.3f})\n"
        f"Reasoning: {trend}\n"
        f"- HR mean: {hr_mean:.2f} bpm, RR mean: {rr_mean:.4f} s\n"
        f"- HRV: SDNN={sdnn:.4f}, RMSSD={rmssd:.4f}, pNN50={pnn50:.2f}\n"
        f"- Signal variance: ECG={ecg_var:.4f}, PPG={ppg_var:.4f}\n"
        f"- ECG-PPG coupling (corr): {coupling:.4f}"
    )


def print_explanations_in_order(
    X_test: np.ndarray, preds: np.ndarray, probs: np.ndarray, labels: np.ndarray
) -> None:
    print("\n=== EXPLANATION LAYER ===")

    alert_idx = np.where(preds == 0)[0]
    drowsy_idx = np.where(preds == 1)[0]

    if len(alert_idx) > 0:
        i = int(alert_idx[0])
        print("\n[ALERT]")
        print(build_reasoning_text(X_test[i], pred_label=0, confidence=float(probs[i, 0])))
        print(f"Ground truth: {'Alert' if labels[i] == 0 else 'Drowsy'}")
    else:
        print("\n[ALERT]")
        print("No sample predicted as Alert in this test split.")

    if len(drowsy_idx) > 0:
        i = int(drowsy_idx[0])
        print("\n[DROWSY]")
        print(build_reasoning_text(X_test[i], pred_label=1, confidence=float(probs[i, 1])))
        print(f"Ground truth: {'Drowsy' if labels[i] == 1 else 'Alert'}")
    else:
        print("\n[DROWSY]")
        print("No sample predicted as Drowsy in this test split.")


def run_svm(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> None:
    Xf_train = extract_svm_features(X_train)
    Xf_test = extract_svm_features(X_test)

    scaler = StandardScaler()
    Xf_train = scaler.fit_transform(Xf_train)
    Xf_test = scaler.transform(Xf_test)

    clf = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    clf.fit(Xf_train, y_train)
    pred = clf.predict(Xf_test)

    print("\n=== Multimodal SVM ===")
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["Alert", "Drowsy"]))


def run_cnn(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> None:
    # Convert (N, T, C) -> (N, C, T)
    X_train_t = torch.tensor(np.transpose(X_train, (0, 2, 1)), dtype=torch.float32)
    X_test_t = torch.tensor(np.transpose(X_test, (0, 2, 1)), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64, shuffle=False)

    model = MultiModalCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epochs = 12
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
        print(f"Epoch {epoch + 1:02d}/{epochs} - loss: {running_loss / max(1, len(train_loader)):.4f}")

    model.eval()
    preds = []
    probs = []
    labels = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            out = model(xb)
            prob = torch.softmax(out, dim=1).cpu().numpy()
            p = torch.argmax(out, dim=1).cpu().numpy()
            preds.extend(p.tolist())
            probs.extend(prob.tolist())
            labels.extend(yb.numpy().tolist())

    preds = np.asarray(preds)
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels)

    print("\n=== Multimodal 1D CNN ===")
    print("Accuracy:", round(accuracy_score(labels, preds), 4))
    print("Confusion matrix:\n", confusion_matrix(labels, preds))
    print(classification_report(labels, preds, target_names=["Alert", "Drowsy"]))
    print_explanations_in_order(X_test, preds, probs, labels)


def main() -> None:
    X, y = load_npz_pair()

    print("Loaded multimodal segments:", X.shape)
    print("Label distribution:", np.bincount(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    run_svm(X_train, X_test, y_train, y_test)
    run_cnn(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
